#!/usr/bin/env python3
"""Pack the immutable inputs and fork targets of the streaming heads (CPU).

For every model, under <root>/step/nl-v1/inputs/<model>/:
  inputs.jsonl       2,000-sequence cohort (1,400 TRAIN + 600 TEST), from cohort_select.py extend
  step-inputs.jsonl  original 400-sequence cohort (its 120 TEST sequences are the frozen step test)
  fork-inputs.jsonl  fork-prefix list (fork_prefix_inputs.py)
  fork/              index.npz, counts.npy, within.npy, prepared.json from linear_stack.py prepare,
                     plus targets.npy: the literal archived 8-branch top-k at N in {1,2,4,16}
  step-targets/      actual routes and tokens of the 120 frozen TEST sequences
"""
# from 代码/step_nonlinear_prepare_v1.py and 代码/step_nonlinear_targets_v1.py
import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from common import DEFAULT_ROOT, FORK_DIRS, MODELS, sha

NS = (1, 2, 4, 16)


def prepare(root, model):
    # from 代码/step_nonlinear_prepare_v1.py
    out = root/'step/nl-v1/inputs'/model
    out.mkdir(parents=True, exist_ok=True)
    sources = {'inputs.jsonl': root/'step/feat2/inputs'/f'{model}.jsonl',
               'step-inputs.jsonl': root/'step/inputs'/f'{model}.jsonl',
               'fork-inputs.jsonl': root/'step/fork11'/f'{model}-inputs.jsonl'}
    for target, source in sources.items():
        shutil.copy2(source, out/target)
    fork = out/'fork'
    fork.mkdir(exist_ok=True)
    for name in ['index.npz', 'counts.npy', 'within.npy', 'prepared.json']:
        shutil.copy2(root/'step/fork11'/model/name, fork/name)
    dest = out/'step-targets'
    dest.mkdir(exist_ok=True)
    manifest = json.loads((root/'step/feat'/model/'manifest.json').read_text())
    for r in manifest['sequences']:
        if r['split'] != 'test':
            continue
        source = root/'step/feat'/model/r['file']
        with np.load(source) as z:
            np.savez_compressed(dest/source.name, topk_idx=z['topk_idx'], token_id=z['token_id'])


def targets(root, model):
    # from 代码/step_nonlinear_targets_v1.py: literal frozen fork targets, preserving branch order
    out = root/'step/nl-v1/inputs'/model/'fork'
    prepared = json.loads((out/'prepared.json').read_text())
    base = root/'fork'/FORK_DIRS[model]
    assert sha(base/'manifest.json') == prepared['fork_manifest_sha256']
    manifest = json.loads((base/'manifest.json').read_text())
    index = np.load(out/'index.npz')
    counts = np.load(out/'counts.npy', mmap_mode='r')
    lookup = {(str(index['prompts'][p]), int(t)): i for i, (p, t) in enumerate(zip(index['pid'], index['t']))}
    L, E, k = prepared['L'], prepared['E'], prepared['k']
    M = len(index['pid'])
    labels = np.zeros((M, 4, 8, L, k), np.uint8)
    seen = np.zeros((M, 4), bool)
    for shard in manifest['shards']:
        for row in shard['capture']['files']:
            with np.load(base/shard['shard']/row['file']) as z:
                for tstr, lengths in row['branch_lengths'].items():
                    t = int(tstr)
                    i = lookup[row['id'], t]
                    routes = [z[f'b{t}_{b}_topk'] for b in range(8)]
                    for ni, N in enumerate(NS):
                        old = (1, 2, 4, 8, 16, 32, 64).index(N)
                        if not index['valid'][i, old]:
                            continue
                        assert min(lengths) >= N
                        raw = np.stack([a[N-1] for a in routes]).astype(np.uint8)
                        binary = np.zeros((8, L, E), np.uint8)
                        np.put_along_axis(binary, raw.astype(int), 1, -1)
                        np.testing.assert_array_equal(binary.sum(0), counts[i, old])
                        if seen[i, ni]:
                            np.testing.assert_array_equal(labels[i, ni], raw)
                        labels[i, ni] = raw
                        seen[i, ni] = True
    np.testing.assert_array_equal(seen, index['valid'][:, [0, 1, 2, 4]])
    np.save(out/'targets.npy', labels)
    (out/'targets-manifest.json').write_text(json.dumps(dict(model=model, horizons=NS, target_sha256=sha(out/'targets.npy'),
        states=M, shape=list(labels.shape), literal_archived_topk=True), indent=2))
    print(model, 'literal targets', labels.shape, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    p.add_argument('--models', nargs='+', choices=MODELS, default=list(MODELS))
    a = p.parse_args()
    for model in a.models:
        prepare(a.root, model)
        targets(a.root, model)


if __name__ == '__main__':
    main()
