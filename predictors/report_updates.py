#!/usr/bin/env python3
"""Score the streaming heads and the update/data ablation with a paired nested bootstrap (CPU).

Groups per model, architecture (MLP, TF1) and N in {1, 2, 4, 16}:
  small_original  pilot400 (400 TRAIN sequences, 3,200 updates)
  small_equal     pilot400 continued to 11,200 updates (equal_updates.py)
  full            all 1,400 TRAIN sequences, 11,200 updates (the N=2/4/16 frozen heads)

Paired effects: extra_updates = small_equal - small_original,
extra_data_equal_updates = full - small_equal, total = full - small_original.
The bootstrap uses 2,000 shared outer draws of TEST prompts (seed 20261107);
fork points are resampled within each drawn prompt occurrence, so all groups,
models and horizons are paired. Macro = equal-weight mean over the five models.
Outputs fork_scores.csv, paired_deltas.csv, step_scores.csv,
step_paired_deltas.csv, mean4_scores.csv, mean4_paired_deltas.csv, methods.json.
"""
# from 代码/step_nl3_report_v1.py
import argparse
import json
from pathlib import Path

import numpy as np

from common import DEFAULT_ROOT, MODELS, read_jsonl, reference_rho
from head_stats import (METRICS, NS, describe, fork_data, fork_labels, fork_statistics, nested_weights,
                        step_statistics, test_prompt_pool, writecsv)

ARCHES = ('mlp', 'tf1')
GROUPS = ('small_original', 'small_equal', 'full')
SEED = 20261107
COMPARISONS = [('small_equal', 'small_original', 'extra_updates'),
               ('full', 'small_equal', 'extra_data_equal_updates'),
               ('full', 'small_original', 'total')]


def group_path(heads, equal, model, group):
    return equal/model/'equal_steps' if group == 'small_equal' else heads/model/('full' if group == 'full' else 'pilot400')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    p.add_argument('--heads', type=Path, help='stream_heads.py outputs, default <root>/step/nl-v1')
    p.add_argument('--equal', type=Path, help='equal_updates.py outputs, default <root>/step/nl3-v1')
    p.add_argument('--rho', type=Path, required=True, help='experiment-10 rho.csv (model, N, layer, cohort, rho)')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--draws', type=int, default=2000)
    p.add_argument('--groups', nargs='+', choices=GROUPS, default=list(GROUPS))
    a = p.parse_args()
    heads = a.heads or a.root/'step/nl-v1'
    equal = a.equal or a.root/'step/nl3-v1'
    inputs = a.root/'step/nl-v1/inputs'
    a.out.mkdir(parents=True, exist_ok=True)
    assignments = json.loads((a.root/'clean/split.json').read_text())['assignments']
    reference = reference_rho(a.rho, NS)
    # Shared outer prompt draws keep cross-model correlations in the macro.
    prompt_pool = test_prompt_pool(inputs, MODELS, lambda m: read_jsonl(inputs/m/'step-inputs.jsonl'))
    assert all(assignments[p] == 'test' for p in prompt_pool)
    prompt_draws = np.random.default_rng(SEED).integers(len(prompt_pool), size=(a.draws, len(prompt_pool)))
    scores, deltas, step_scores, step_deltas = [], [], [], []
    fork_boot, step_boot = {}, {}
    for model in MODELS:
        inp = inputs/model
        info = json.loads((heads/model/'method.json').read_text())
        ix = np.load(inp/'fork/index.npz')
        groupdata = {}
        for group in a.groups:
            indices, values = fork_data(group_path(heads, equal, model, group), ARCHES)
            np.testing.assert_array_equal(indices, np.flatnonzero(~ix['train']))
            groupdata[group] = (indices, values)
        indices = next(iter(groupdata.values()))[0]
        all_pid = ix['prompts'][ix['pid'][indices]].astype(str)
        all_weights = nested_weights(all_pid, prompt_pool, prompt_draws, SEED)
        for ni, N in enumerate(NS):
            valid, selected, q, w, labels = fork_labels(inp/'fork', ni, indices, info['L'])
            pid = ix['prompts'][ix['pid'][selected]].astype(str)
            assert all(assignments[s] == 'test' for s in pid)
            pred = {(group, arch): values[arch][valid, ni] for group, (_, values) in groupdata.items() for arch in ARCHES}
            estimates = fork_statistics(q, w, labels, pred, all_weights[:, valid], info['E'], info['k'], reference[model, N])
            for (group, arch), values in estimates.items():
                fork_boot[model, group, arch, N] = values
                scores.append(dict(model=model, group=group, arch=arch, N=N, states=len(selected), prompts=len(set(pid)),
                    train_sequences=400 if group != 'full' else 1400, updates=3200 if group == 'small_original' else 11200,
                    rho_exp10=reference[model, N], **describe(values, METRICS)))
            print(model, 'fork', N, 'states', len(selected), flush=True)
        del groupdata
        # The frozen 120-sequence step TEST: same files, targets and positions for every group.
        original_paths = sorted((group_path(heads, equal, model, a.groups[0])/'step').glob('*.npz'))
        seq_pid = [path.stem.rsplit('_s', 1)[0] for path in original_paths]
        assert all(assignments[s] == 'test' for s in seq_pid)
        weights = nested_weights(seq_pid, prompt_pool, prompt_draws, SEED+100)
        for ni, N in enumerate(NS):
            metadata = None
            for group in a.groups:
                paths = sorted((group_path(heads, equal, model, group)/'step').glob('*.npz'))
                assert [p.name for p in paths] == [p.name for p in original_paths]
                vals, meta = step_statistics(paths, info, ni, weights, ARCHES, metadata)
                metadata = metadata or meta
                for arch, values in vals.items():
                    step_boot[model, group, arch, N] = values
                    step_scores.append(dict(model=model, group=group, arch=arch, N=N, sequences=len(paths),
                        prompts=len(set(seq_pid)), **describe(values, METRICS[7:])))
            print(model, 'step', N, flush=True)
    # Macro = equal-model arithmetic mean of the metrics, not pooled heterogeneous experts.
    for store in (fork_boot, step_boot):
        for group in a.groups:
            for arch in ARCHES:
                for N in NS:
                    store['macro', group, arch, N] = np.mean([store[m, group, arch, N] for m in MODELS], axis=0)
    for model in (*MODELS, 'macro'):
        for arch in ARCHES:
            for N in NS:
                if model == 'macro':
                    for group in a.groups:
                        scores.append(dict(model=model, group=group, arch=arch, N=N,
                            train_sequences=2000 if group != 'full' else 7000, updates_per_model=3200 if group == 'small_original' else 11200,
                            **describe(fork_boot[model, group, arch, N], METRICS)))
                        step_scores.append(dict(model=model, group=group, arch=arch, N=N,
                            **describe(step_boot[model, group, arch, N], METRICS[7:])))
                for candidate, baseline, effect in COMPARISONS:
                    if not {candidate, baseline} <= set(a.groups):
                        continue
                    common = dict(model=model, arch=arch, N=N, candidate=candidate, baseline=baseline, effect=effect)
                    deltas.append(dict(**common, **describe(fork_boot[model, candidate, arch, N]-fork_boot[model, baseline, arch, N], METRICS)))
                    step_deltas.append(dict(**common, **describe(step_boot[model, candidate, arch, N]-step_boot[model, baseline, arch, N], METRICS[7:])))
    mean_scores, mean_deltas = [], []
    for arch in ARCHES:
        averages = {group: np.mean([fork_boot['macro', group, arch, N] for N in NS], axis=0) for group in a.groups}
        for group, values in averages.items():
            mean_scores.append(dict(model='macro', group=group, arch=arch, horizons='1/2/4/16', **describe(values, METRICS)))
        for candidate, baseline, effect in COMPARISONS:
            if not {candidate, baseline} <= set(a.groups):
                continue
            mean_deltas.append(dict(model='macro', arch=arch, candidate=candidate, baseline=baseline, effect=effect,
                                    **describe(averages[candidate]-averages[baseline], METRICS)))
    writecsv(a.out/'mean4_scores.csv', mean_scores)
    writecsv(a.out/'mean4_paired_deltas.csv', mean_deltas)
    writecsv(a.out/'fork_scores.csv', scores)
    writecsv(a.out/'paired_deltas.csv', deltas)
    writecsv(a.out/'step_scores.csv', step_scores)
    writecsv(a.out/'step_paired_deltas.csv', step_deltas)
    np.savez_compressed(a.out/'bootstrap.npz', keys=np.asarray([list(k) for k in fork_boot], str), values=np.stack(list(fork_boot.values())))
    (a.out/'methods.json').write_text(json.dumps(dict(draws=a.draws, seed=SEED, groups=a.groups, prompt_pool=len(prompt_pool),
        models=list(MODELS), horizons=NS, architectures=ARCHES,
        bootstrap='shared outer TEST prompt draws across all models/groups; resample fork points within every sampled prompt occurrence, then apply the N-validity masks; step: resample sequences within prompt and keep all their positions; paired differences use identical draws',
        confidence='percentile 95%; conditional on fitted head weights, archived K=8 branches and frozen experiment-10 rho',
        formulas='B=trace Var(q8,ddof=1)-W/8; D=mean||p-q8||^2-W/8; kappa=(B-D)/(B+W); matched=kappa/(B/(B+W)); exp10=kappa/frozen_rho10'), indent=2)+'\n')


if __name__ == '__main__':
    main()
