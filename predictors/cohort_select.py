#!/usr/bin/env python3
"""Pick the teacher-forced step cohorts from the clean generations (CPU).

stage base:   280 TRAIN + 120 TEST sequences per model, domain-stratified,
              seed 20261105 -> <root>/step/inputs/<model>.jsonl
stage extend: keep those 400 rows unchanged and add new prompts up to 2,000
              per model (1,400 TRAIN + 600 TEST), seed 20261107 + model index
              -> <root>/step/feat2/inputs/<model>.jsonl

The prompt-level split comes from <root>/clean/split.json; no prompt crosses it.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from common import DEFAULT_ROOT, MODELS, write_jsonl


def clean_rows(root, model, exclude_ids=()):
    keep = {(r['id'], r['sample']) for r in pq.read_table(root/'clean'/model/'sequences.parquet').to_pylist()}
    rows = [json.loads(s) for p in sorted((root/'gen'/model).glob('*.jsonl')) for s in p.open()]
    return [r for r in rows if (r['id'], r['sample']) in keep and not r['is_control'] and r['id'] not in exclude_ids]


def stratified(eligible, target, rng):
    """Largest-remainder domain quotas, then a seeded draw inside each domain."""
    domains = sorted({r['domain'] for r in eligible})
    counts = np.array([sum(r['domain'] == d for r in eligible) for d in domains])
    quota = counts/counts.sum()*target
    sizes = np.floor(quota).astype(int)
    sizes[np.argsort(-(quota-sizes), kind='stable')[:target-sizes.sum()]] += 1
    assert (sizes <= counts).all()
    out = []
    for d, n in zip(domains, sizes):
        group = sorted([r for r in eligible if r['domain'] == d], key=lambda r: (r['id'], r['sample']))
        out.extend(group[i] for i in rng.choice(len(group), n, replace=False))
    return out


def base(root):
    # from 代码/step_prepare_v1.py
    split = json.loads((root/'clean/split.json').read_text())['assignments']
    rng = np.random.default_rng(20261105)  # one stream shared across models, in MODELS order
    for model in MODELS:
        rows = clean_rows(root, model)
        selected = []
        for side, target in [('train', 280), ('test', 120)]:
            eligible = [r for r in rows if split[r['id']] == side]
            selected.extend(dict(r, split=side) for r in stratified(eligible, target, rng))
        selected.sort(key=lambda r: (r['id'], r['sample']))
        write_jsonl(root/'step/inputs'/f'{model}.jsonl', selected)
        print(model, len(selected), 'sequences', flush=True)


def extend(root, count):
    # from 代码/step_feat2_prepare.py
    assignments = json.loads((root/'clean/split.json').read_text())['assignments']
    for mi, model in enumerate(MODELS):
        old = [json.loads(s) for s in (root/'step/inputs'/f'{model}.jsonl').read_text().splitlines()]
        assert len(old) == 400
        oldids = {r['id'] for r in old}
        pool = clean_rows(root, model, exclude_ids=oldids)
        rng = np.random.default_rng(20261107+mi)
        added = []
        for side, target in [('train', count*7//10), ('test', count-count*7//10)]:
            target -= sum(r['split'] == side for r in old)
            eligible = [r for r in pool if assignments[r['id']] == side]
            added.extend(dict(r, split=side) for r in stratified(eligible, target, rng))
        # Old order and contents stay intact; new rows are disjoint even at prompt level.
        selected = old+sorted(added, key=lambda r: (r['id'], r['sample']))
        assert len({(r['id'], r['sample']) for r in selected}) == count
        assert all(r['split'] == assignments[r['id']] for r in selected)
        path = root/'step/feat2/inputs'/f'{model}.jsonl'
        content = ''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in selected)
        if path.exists():
            assert path.read_text() == content, 'Refusing to change an existing cohort'
        else:
            write_jsonl(path, selected)
        print(model, len(selected), 'sequences', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=['base', 'extend'])
    p.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    p.add_argument('--count', type=int, default=2000)
    a = p.parse_args()
    base(a.root) if a.stage == 'base' else extend(a.root, a.count)


if __name__ == '__main__':
    main()
