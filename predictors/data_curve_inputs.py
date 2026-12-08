#!/usr/bin/env python3
"""Build the nested 7k / 14k / max (18.9k) TRAIN cohorts of the data curve (CPU).

The cohorts are capped by the clean generation pool, never filled by
duplicating samples. Every TRAIN sequence excludes TEST and fork-TEST prompt
ids, raw prompt texts that also occur in TEST, and model-specific prompt-token
hashes of those prompts. Per model:
  7k   the original 1,400 TRAIN sequences (a collision is replaced within its domain)
  14k  7k plus 1,400 additions stratified by the remaining domains (seed 20261107 + model index)
  max  every remaining eligible clean TRAIN sequence
The 600 TEST sequences are unchanged. Output: <root>/step/nl4-v1/inputs/<model>/
{7k,14k,max,test}.jsonl, test-targets/, and <root>/step/nl4-v1/pool-audit.json.
"""
# from 代码/step_nl4_prepare_v1.py
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from common import DEFAULT_ROOT, MODELS, sha

SEED = 20261107


def immutable(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        assert path.read_text() == data, path
    else:
        path.write_text(data)


def prompt_hash(r):
    return hashlib.sha256(json.dumps(r['prompt_ids']).encode()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    a = p.parse_args()
    root = a.root
    out = root/'step/nl4-v1'
    assignments = json.loads((root/'clean/split.json').read_text())['assignments']
    raw = [json.loads(s) for s in (root/'inputs/inputs.jsonl').read_text().splitlines()]
    text_hash = {r['id']: hashlib.sha256(r['text'].encode()).hexdigest() for r in raw}
    test_text = {text_hash[pid] for pid, side in assignments.items() if side == 'test'}
    summary = {}
    for mi, model in enumerate(MODELS):
        inp = root/'step/nl-v1/inputs'/model
        old = [json.loads(s) for s in (inp/'inputs.jsonl').read_text().splitlines()]
        base = [r for r in old if r['split'] == 'train']
        test = [r for r in old if r['split'] == 'test']
        assert len(base) == 1400 and len(test) == 600
        ix = np.load(inp/'fork/index.npz')
        fork_test = set(map(str, ix['prompts'][ix['pid'][~ix['train']]]))
        forbidden = {pid for pid, side in assignments.items() if side == 'test'} | fork_test
        allowed = {(r['id'], r['sample']) for r in pq.read_table(root/'clean'/model/'sequences.parquet').to_pylist()}
        pool = [json.loads(s) for path in sorted((root/'gen'/model).glob('*.jsonl')) for s in path.open()]
        token_test = {prompt_hash(r) for r in pool if r['id'] in forbidden}
        eligible = [dict(r, split='train') for r in pool if not r['is_control']
                    and (r['id'], r['sample']) in allowed and assignments[r['id']] == 'train'
                    and r['id'] not in forbidden and text_hash[r['id']] not in test_text
                    and prompt_hash(r) not in token_test]
        keys = {(r['id'], r['sample']) for r in eligible}
        assert len(keys) == len(eligible)
        removed = [r for r in base if (r['id'], r['sample']) not in keys]
        base = [r for r in base if (r['id'], r['sample']) in keys]
        used_base = {(r['id'], r['sample']) for r in base}
        for domain, count in sorted(Counter(r['domain'] for r in removed).items()):
            replacements = sorted((r for r in eligible if r['domain'] == domain and (r['id'], r['sample']) not in used_base),
                                  key=lambda r: hashlib.sha256(f"nl4-repair/{r['id']}/{r['sample']}".encode()).hexdigest())[:count]
            assert len(replacements) == count
            base.extend(replacements)
            used_base.update((r['id'], r['sample']) for r in replacements)
        assert len(base) == 1400
        # Additions follow the domain proportions of the remaining clean TRAIN pool.
        used = {(r['id'], r['sample']) for r in base}
        remaining = [r for r in eligible if (r['id'], r['sample']) not in used]
        domains = sorted({r['domain'] for r in remaining})
        counts = np.array([sum(r['domain'] == d for r in remaining) for d in domains])
        quota = counts/counts.sum()*1400
        sizes = np.floor(quota).astype(int)
        sizes[np.argsort(-(quota-sizes), kind='stable')[:1400-sizes.sum()]] += 1
        assert (sizes <= counts).all()
        middle = []
        rng = np.random.default_rng(SEED+mi)
        for domain, size in zip(domains, sizes):
            group = sorted((r for r in remaining if r['domain'] == domain), key=lambda r: (r['id'], r['sample']))
            middle.extend(group[i] for i in rng.choice(len(group), int(size), replace=False))
        midkeys = {(r['id'], r['sample']) for r in middle}
        full = base+sorted(middle, key=lambda r: (r['id'], r['sample']))+sorted(
            (r for r in remaining if (r['id'], r['sample']) not in midkeys), key=lambda r: (r['id'], r['sample']))
        cohorts = {'7k': base, '14k': full[:2800], 'max': full}
        details = {}
        for label, rows in cohorts.items():
            dest = out/'inputs'/model/(label+'.jsonl')
            immutable(dest, ''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows))
            details[label] = dict(sequences=len(rows), prompts=len({r['id'] for r in rows}), input_sha256=sha(dest),
                                  target_updates=len(full), native_updates=len(rows))
        testpath = out/'inputs'/model/'test.jsonl'
        immutable(testpath, ''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in test))
        targets = out/'inputs'/model/'test-targets'
        targets.mkdir(exist_ok=True)
        manifest = json.loads((root/'step/feat2'/model/'manifest.json').read_text())
        files = {(r['id'], r['sample']): r['file'] for r in manifest['sequences']}
        for r in test:
            dest = targets/f"{r['id']}_s{r['sample']}.npz"
            if dest.exists():
                continue
            with np.load(root/'step/feat2'/model/files[r['id'], r['sample']]) as z:
                np.testing.assert_array_equal(z['token_id'], r['gen_ids'])
                np.savez_compressed(dest, token_id=z['token_id'], topk_idx=z['topk_idx'])
        summary[model] = dict(clean_train_available=len(eligible), cohorts=details, test_sequences=600,
                              test_sha256=sha(testpath), replaced_original_train_sequences=len(removed))
        print(model, len(eligible), 'eligible TRAIN sequences', flush=True)
    result = dict(models=summary, seed=SEED,
                  actual_train_totals={label: sum(s['cohorts'][label]['sequences'] for s in summary.values()) for label in ('7k', '14k', 'max')})
    immutable(out/'pool-audit.json', json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(result['actual_train_totals']), flush=True)


if __name__ == '__main__':
    main()
