#!/usr/bin/env python3
"""Fork captures of one model -> ceiling rho(N), best recall, information I(N) and routing memory tau (CPU).

  python measure_ceiling.py --captures data/fork/<model> --model <name> [--out results_new/<name>]
                            [--bias router_bias.npy] [--n-group G --topk-group K]

Reads every shard folder written by collect/fork_capture.py (manifest.json plus
one <id>.npz per prompt), builds the per-fork branch statistics and writes:

  stats.npz        per-fork sufficient statistics (cache; reused unless --reextract)
  rho.csv          rho(N) per layer, early/middle/late thirds and all layers, with prompt-bootstrap CIs
  recall.csv       plug-in and leave-one-branch-out Recall* at budgets 1k, 2k, 4k, 8k
  rho_memory.csv   exponential fit of rho(N) (Brier explained-variance proxy)
  information.csv  additive marginal mutual information I(N), plug-in and jackknife
  memory.csv       routing memory tau from I(N); the blog's tau is cohort complete64,
                   fit including_N0, estimator jackknife, layer all

The N = 0 target is the deterministic native selection at the fork token,
recomputed from the stored raw router logits. Sigmoid routers (DeepSeek-V3
style) need their score-correction bias as an [L, E] array (--bias) and their
group-limited routing settings; softmax routers need neither.

Extraction loop and driver from 结果/10-逐步预测上限/analyze.py (extract and analyze);
the checksum, done-file and attention-extras assertions of that cluster run
are replaced by the per-file checks in collect/integrity.py.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from moerp.ceiling import TARGETS, fork_targets, information_tables, rho_tables
from moerp.router import native_topk

BUDGET_COLUMNS = 4


# from 结果/10-逐步预测上限/analyze.py (extract)
def extract(captures, router, bias, n_group, topk_group, prompts=None):
    shards = sorted(p for p in Path(captures).iterdir() if p.is_dir() and (p / 'manifest.json').exists())
    if not shards:
        raise SystemExit(f'no shard folder with manifest.json under {captures}')
    manifests = [(d, json.loads((d / 'manifest.json').read_text(encoding='utf-8'))) for d in shards]
    first = manifests[0][1]
    E, k, layers = first['experts'], first['top_k'], first['layers']
    for _, m in manifests:
        assert (m['experts'], m['top_k'], m['layers']) == (E, k, layers), 'shards disagree on model geometry'
    router = router or first['router']
    L = len(layers)
    entries = [(d, f) for d, m in manifests for f in m['files']]
    ids = [f['id'] for _, f in entries]
    assert len(ids) == len(set(ids)), 'duplicate prompt id across shards'
    if prompts is None:
        prompts = sorted(ids)
    else:
        missing = sorted(set(prompts) - set(ids))
        assert not missing, f'{len(missing)} selected prompts have no capture, e.g. {missing[:3]}'
        prompts = sorted(prompts)
    lookup = {p: i for i, p in enumerate(prompts)}
    if router == 'sigmoid' and bias is None:
        raise SystemExit('sigmoid router: pass --bias with the [L, E] score-correction bias')
    if bias is None:
        bias = np.zeros((L, E))
    assert bias.shape == (L, E), f'bias shape {bias.shape} != {(L, E)}'
    # moerp.router.native_topk switches on the model name: a Qwen-prefixed name selects on raw logits.
    label = 'Qwen' if router in ('softmax', 'gpt_oss') else 'sigmoid'

    nmax = 3*len(prompts)
    counts = np.zeros((nmax, len(TARGETS), L, E), np.uint16)
    within = np.zeros((nmax, len(TARGETS), L), np.float32)
    recall = np.zeros((nmax, len(TARGETS), L, BUDGET_COLUMNS), np.float32)
    lobo = np.zeros_like(recall)
    valid = np.zeros((nmax, len(TARGETS)), bool)
    pid = np.empty(nmax, np.int32)
    ts = np.empty(nmax, np.int32)
    lengths_all = np.empty((nmax, 8), np.int32)
    m = 0
    for count, (directory, entry) in enumerate(entries, 1):
        if entry['id'] not in lookup:
            continue
        with np.load(directory / entry['file'], allow_pickle=False) as z:
            for tstr, lengths in entry['branch_lengths'].items():
                t = int(tstr)
                pid[m], ts[m], lengths_all[m] = lookup[entry['id']], t, lengths
                idx = [z[f'b{t}_{b}_topk'] for b in range(8)]
                assert all(x.shape == (n, L, k) for x, n in zip(idx, lengths))
                current = native_topk(z[f'fork_{t}_logits'], label, bias, k, n_group, topk_group)
                for N, (c, sw, rec, held) in fork_targets(idx, lengths, current, E, k).items():
                    ni = TARGETS.index(N)
                    valid[m, ni] = True
                    counts[m, ni], within[m, ni], recall[m, ni], lobo[m, ni] = c, sw, rec, held
                m += 1
        if count % 100 == 0:
            print('extract', count, 'prompts', m, 'fork states', flush=True)
    stats = dict(counts=counts[:m], within=within[:m], recall=recall[:m], lobo=lobo[:m],
                 valid=valid[:m], pid=pid[:m], t=ts[:m], lengths=lengths_all[:m], prompts=np.asarray(prompts),
                 layers=np.asarray(layers), E=np.int64(E), k=np.int64(k))
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--captures', type=Path, required=True, help='model folder with shard-XX/ capture folders')
    p.add_argument('--model', required=True, help='label written into every row')
    p.add_argument('--out', type=Path, help='output folder (default: results_new/<model>)')
    p.add_argument('--prompts', type=Path, help='prompt_ids.json; every listed prompt must have a capture')
    p.add_argument('--router', choices=('softmax', 'sigmoid', 'gpt_oss'),
                   help='router kind (default: the "router" field of the capture manifest)')
    p.add_argument('--bias', type=Path, help='.npy [L, E] score-correction bias (sigmoid routers)')
    p.add_argument('--n-group', type=int, default=1, help='expert groups (DeepSeek-V3 style n_group)')
    p.add_argument('--topk-group', type=int, default=1, help='groups kept per token (topk_group)')
    p.add_argument('--bootstraps', type=int, default=1000)
    p.add_argument('--reextract', action='store_true', help='rebuild stats.npz even if it exists')
    a = p.parse_args()
    out = a.out or Path('results_new') / a.model
    out.mkdir(parents=True, exist_ok=True)
    cache = out / 'stats.npz'
    if cache.exists() and not a.reextract:
        with np.load(cache) as z:
            d = {key: z[key] for key in z.files}
    else:
        prompts = json.loads(a.prompts.read_text(encoding='utf-8')) if a.prompts else None
        bias = np.load(a.bias) if a.bias else None
        d = extract(a.captures, a.router, bias, a.n_group, a.topk_group, prompts)
        np.savez_compressed(cache, **d)
    layers = d['layers'].tolist()
    rho, recall, rho_memory, _ = rho_tables(d, layers, a.model, a.bootstraps)
    info, memory, _ = information_tables(d, layers, a.model, a.bootstraps)
    for name, rows in (('rho', rho), ('recall', recall), ('rho_memory', rho_memory),
                       ('information', info), ('memory', memory)):
        pd.DataFrame(rows).to_csv(out / (name + '.csv'), index=False)
    head = [r for r in rho if r['cohort'] == 'horizon_complete' and r['layer'] == 'all']
    print('rho(N), all layers:', ', '.join(f"{r['N']}: {r['rho']:.3f}" for r in head))
    tau = [r for r in memory if r['layer'] == 'all' and r['fit'] == 'including_N0' and r['estimator'] == 'jackknife']
    print('routing memory tau (jackknife MI, complete64): %.2f steps [%.2f, %.2f]'
          % (tau[0]['memory_steps'], tau[0]['ci_low'], tau[0]['ci_high']))
    print('wrote', out)


if __name__ == '__main__':
    main()
