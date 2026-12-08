#!/usr/bin/env python3
"""Integrity checks for fork captures, plus a CPU audit of a whole model folder.

  python integrity.py --model-dir data/fork/<model> --prompt-ids data/fork/prompt_ids.json
                      [--report data/fork/<model>/audit.json]

The audit reads every array (including the ZIP CRC), checks prompt coverage and
writes per-file SHA-256 digests. Forks skipped because the trunk ended early are
reported separately from missing data.
"""
import argparse
import collections
import hashlib
import json
import os
from pathlib import Path

import numpy as np

FORKS = (16, 64, 256)
BRANCHES = 8
MAX_BRANCH_TOKENS = 64


# from 代码/fork_integrity.py atomic_json
def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    os.replace(temp, path)


# from 代码/fork_integrity.py check_capture
def check_capture(path, entry, layers, experts, k, expected=None):
    """Raise on missing, truncated, non-finite, malformed or wrong-token arrays.

    The optional fork_<t>_residual array (pre-FFN residual stream, written by
    collect/fork_capture.py) is checked when present; older captures lack it.
    """
    with np.load(path, allow_pickle=False) as z:
        arrays = {key: z[key] for key in z.files}
    prompt, trunk = arrays['prompt_ids'], arrays['trunk_ids']
    assert prompt.ndim == trunk.ndim == 1 and len(prompt)
    assert prompt.dtype == trunk.dtype == np.int32
    keys = {'prompt_ids', 'trunk_ids'}
    row = dict(id=entry['id'], prompt_ids=prompt.tolist(), trunk_ids=trunk.tolist(),
               skipped=entry['skipped'], branches={}, source='verified_capture_tokens')
    assert set(map(int, entry['branch_lengths'])) | set(entry['skipped']) == set(FORKS)
    assert not (set(map(int, entry['branch_lengths'])) & set(entry['skipped']))
    for ts, lengths in entry['branch_lengths'].items():
        t = int(ts)
        assert t <= len(trunk) and len(lengths) == BRANCHES
        hidden, logits, residual = f'fork_{t}_hidden', f'fork_{t}_logits', f'fork_{t}_residual'
        assert arrays[hidden].ndim == 2 and arrays[hidden].shape[0] == layers
        assert arrays[hidden].dtype == np.float16
        assert arrays[logits].shape == (layers, experts) and arrays[logits].dtype == np.float32
        keys.update((hidden, logits))
        if residual in arrays:
            assert arrays[residual].shape == arrays[hidden].shape and arrays[residual].dtype == np.float16
            keys.add(residual)
        row['branches'][ts] = []
        for b, length in enumerate(lengths):
            assert 0 < length <= MAX_BRANCH_TOKENS
            base = f'b{t}_{b}'
            for suffix, shape, dtype in (
                    ('tokens', (length,), np.int32), ('topk', (length, layers, k), np.uint8),
                    ('indices', (length, layers, k + 4), np.uint8),
                    ('scores', (length, layers, k + 4), np.float16)):
                name = base + '_' + suffix
                assert arrays[name].shape == shape and arrays[name].dtype == dtype, name
                keys.add(name)
            idx = arrays[base + '_topk']
            ids = arrays[base + '_indices']
            assert (idx < experts).all() and (ids < experts).all()
            assert (np.diff(np.sort(idx, axis=-1), axis=-1) > 0).all()
            assert (np.diff(np.sort(ids, axis=-1), axis=-1) > 0).all()
            # torch.topk(k) and torch.topk(k+4) may break BF16 ties differently.
            # Their set equality is not a valid integrity invariant; router
            # replay validation checks the actual k-selection independently.
            scores = arrays[base + '_scores']
            # The source also required scores >= 0, which holds for softmax and for the
            # original sigmoid routers; a negative correction bias can break it on other
            # models, so only the ordering is required here.
            assert (scores[..., :-1] >= scores[..., 1:]).all()
            row['branches'][ts].append(dict(token_ids=arrays[base + '_tokens'].tolist()))
    assert keys == set(arrays), sorted(keys ^ set(arrays))
    assert all(np.isfinite(a).all() for a in arrays.values())
    if expected is not None:
        assert row['prompt_ids'] == expected['prompt_ids'] and row['trunk_ids'] == expected['trunk_ids']
        assert set(row['branches']) == set(expected['branches'])
        for ts, branches in row['branches'].items():
            for b, branch in enumerate(branches):
                assert branch['token_ids'] == expected['branches'][ts][b]['token_ids']
    return row


# from 代码/fork_integrity.py audit_model (recovery and export plumbing removed)
def audit_model(model_dir, selected):
    model_dir = Path(model_dir)
    records, errors, duplicate, shards = {}, [], [], []
    skips, totals, validation = collections.Counter(), collections.Counter(), collections.Counter()
    hashes = []
    for directory in sorted(p for p in model_dir.iterdir() if p.is_dir() and (p / 'manifest.json').exists()):
        manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
        if 'layers' not in manifest:
            continue
        entries = {f['id']: f for f in manifest['files']}
        shards.append(dict(shard=directory.name, expected=manifest['prompt_count'], recorded=len(entries)))
        validation.update({k: v for k, v in manifest['validation'].items() if isinstance(v, int)})
        extras = sorted({p.stem for p in directory.glob('*.npz') if not p.name.endswith('.partial.npz')} - set(entries))
        for ident in extras:
            errors.append(dict(id=ident, file=str(directory / (ident + '.npz')), error='unmanifested file'))
        for ident, entry in entries.items():
            path = directory / entry['file']
            try:
                row = check_capture(path, entry, len(manifest['layers']), manifest['experts'], manifest['top_k'])
                if ident in records:
                    duplicate.append(ident)
                records[ident] = row
                skips.update(entry['skipped'])
                for ts, bs in row['branches'].items():
                    totals[int(ts)] += len(bs)
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                hashes.append(dict(file=path.relative_to(model_dir).as_posix(), sha256=digest))
            except Exception as e:
                errors.append(dict(id=ident, file=str(path), error=repr(e), expected_forks=entry['branch_lengths']))
    missing = sorted(selected - records.keys())
    listing = ''.join(f['file'] + ' ' + f['sha256'] + '\n' for f in sorted(hashes, key=lambda x: x['file']))
    report = dict(model=model_dir.name, valid_prompts=len(records), missing_ids=missing, errors=errors,
                  duplicates=duplicate, unexpected_ids=sorted(records.keys() - selected),
                  branches_by_fork=dict(totals), eos_skipped_forks=dict(skips),
                  validation=dict(validation), shards=shards, checksums=hashes,
                  sha256_of_checksums=hashlib.sha256(listing.encode()).hexdigest())
    print(json.dumps({k: v for k, v in report.items()
                      if k in ('model', 'valid_prompts', 'missing_ids', 'errors', 'branches_by_fork', 'validation')}),
          flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model-dir', required=True, type=Path, help='data/fork/<model>, holding shard-XX/ folders')
    p.add_argument('--prompt-ids', default='data/fork/prompt_ids.json', type=Path)
    p.add_argument('--report', type=Path, help='default: <model-dir>/audit.json')
    a = p.parse_args()
    selected = set(json.loads(a.prompt_ids.read_text(encoding='utf-8')))
    report = audit_model(a.model_dir, selected)
    atomic_json(a.report or a.model_dir / 'audit.json', report)
    if report['errors'] or report['missing_ids'] or report['duplicates']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
