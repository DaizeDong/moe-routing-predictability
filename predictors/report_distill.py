#!/usr/bin/env python3
"""Score the distilled students and their teachers on the TEST forks, and write the predictor registry (CPU).

Per model and N in {1, 2, 4, 16}: the six students (distill.py test) and the
teacher (arch for N=1, the validation-selected nl3 MLP or TF1 head for N=2/4/16,
from their immutable GPU fork predictions). 2,000 shared outer TEST-prompt draws
(seed 20261109), fork points resampled within each prompt occurrence.
Outputs fork_scores.csv (macro rows are the equal mean over models) and
best_predictor.json: per N and model, the frozen teacher head (kind, checkpoint
relative to --root, sha256) that defines the blog's "best head".
"""
# from 代码/step_distill_report_v1.py (accuracy table and registry; GPU latency and Pareto parts left out)
import argparse
import json
from pathlib import Path

import numpy as np

from common import DEFAULT_ROOT, MODELS, atomic, reference_rho
from head_stats import METRICS, describe, fork_data, fork_labels, fork_statistics, nested_weights, writecsv

# Same constants as distill.py; repeated so this report runs without torch.
SEED = 20261109
NS = (1, 2, 4, 16)
CANDIDATES = ('linear', 'mlp8', 'mlp16', 'tf32', 'last32', 'last64')


def registry(work, arch_registry):
    bundle = json.loads(arch_registry.read_text())
    result = dict(schema_version=1, status='pending_validation', horizons={},
                  decision='N=1: arch-search head; N=2/4/16: nl3 full TF1 or MLP, chosen on independent TRAIN validation Brier',
                  selection='validation Brier; no TEST selection')
    for N in NS:
        result['horizons'][str(N)] = {}
        for model in MODELS:
            dest = work/model
            meta = json.loads((dest/'prepared.json').read_text())
            selected = json.loads((dest/'teacher-selection.json').read_text()) if (dest/'teacher-selection.json').exists() else None
            if N == 1:
                entry = dict(bundle['horizons']['1'][model], kind='arch',
                             loader='arch_search.load_architecture(best_arch.json, model, 1, root)')
            else:
                entry = dict(kind=selected['chosen'][str(N)] if selected else None, checkpoint=meta['nl3_checkpoint'],
                             checkpoint_sha256=meta['nl3_checkpoint_sha256'], candidates=['tf1', 'mlp'],
                             loader='stream_heads.Predictor(...); checkpoint[models][kind]; horizon index in (1, 2, 4, 16)')
            entry['validation_sha256'] = meta['validation_sha256']
            if selected:
                entry['selection_evidence'] = selected
            result['horizons'][str(N)][model] = entry
    if all((work/m/'teacher-selection.json').exists() for m in MODELS):
        result['status'] = 'complete'
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    p.add_argument('--work', type=Path, help='default <root>/step/distill-v1')
    p.add_argument('--arch-registry', type=Path, required=True, help='best_arch.json from report_arch.py')
    p.add_argument('--rho', type=Path, required=True, help='experiment-10 rho.csv')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--draws', type=int, default=2000)
    a = p.parse_args()
    work = a.work or a.root/'step/distill-v1'
    a.out.mkdir(parents=True, exist_ok=True)
    reg = registry(work, a.arch_registry)
    atomic(a.out/'best_predictor.json', reg)
    assert reg['status'] == 'complete' and all((work/m/'done.json').exists() for m in MODELS)
    original = a.root/'step/nl-v1'
    reference = reference_rho(a.rho, NS)
    pool = set()
    for m in MODELS:
        ix = np.load(original/'inputs'/m/'fork/index.npz')
        pool.update(map(str, ix['prompts'][ix['pid'][~ix['train']]]))
    pool = sorted(pool)
    draws = np.random.default_rng(SEED).integers(len(pool), size=(a.draws, len(pool)))
    scores, boot = [], {}
    for m in MODELS:
        dest = work/m
        cfg = json.loads((dest/'config.json').read_text())
        inp = original/'inputs'/m
        ix = np.load(inp/'fork/index.npz')
        indices, values = fork_data(dest, CANDIDATES)
        np.testing.assert_array_equal(indices, np.flatnonzero(~ix['train']))
        ti, tp = fork_data(original/m/'full', ('mlp', 'tf1'))
        np.testing.assert_array_equal(indices, ti)
        ai, ap = fork_data(a.root/'step/arch-v1/jobs'/f'{m}-N1', ('arch',))
        np.testing.assert_array_equal(indices, ai)
        pid = ix['prompts'][ix['pid'][indices]].astype(str)
        weights = nested_weights(pid, pool, draws, SEED)
        chosen = json.loads((dest/'teacher-selection.json').read_text())['chosen']
        for ni, N in enumerate(NS):
            valid, selected, q, w, labels = fork_labels(inp/'fork', ni, indices, cfg['L'])
            teacher = ap['arch'] if N == 1 else tp[chosen[str(N)]][:, ni]
            if N == 1 and teacher.ndim == 4:
                teacher = teacher[:, 0]
            pred = {name: v[valid, ni] for name, v in values.items()}
            pred['teacher'] = teacher[valid]
            estimates = fork_statistics(q, w, labels, pred, weights[:, valid], cfg['E'], cfg['k'], reference[m, N])
            for name, v in estimates.items():
                boot[m, name, N] = v
                scores.append(dict(model=m, name=name, N=N, states=len(selected), rho_exp10=reference[m, N], **describe(v, METRICS)))
    for name in (*CANDIDATES, 'teacher'):
        for N in NS:
            v = np.mean([boot[m, name, N] for m in MODELS], 0)
            scores.append(dict(model='macro', name=name, N=N, **describe(v, METRICS)))
    writecsv(a.out/'fork_scores.csv', scores)


if __name__ == '__main__':
    main()
