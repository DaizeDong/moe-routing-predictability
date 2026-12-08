#!/usr/bin/env python3
"""Score the data curve (7k / 14k / max TRAIN sequences over five models) with the paired bootstrap (CPU).

Groups: <size>_native (one pass) and <size>_equal (update-matched to the max
cohort). Paired effects: adjacent_data (14k - 7k, max - 14k, per phase) and
extra_updates (equal - native). The blog's "Data 7k -> 14k" and
"Data 14k -> 18.9k" rows are effect adjacent_data, phase equal, arch tf1,
model macro. Also fits two predeclared curves a + b (n/7000)^(-alpha),
alpha in {0.5, 1}, to the three equal-update points (descriptive only).
Outputs fork_scores.csv, paired_deltas.csv, step_scores.csv,
step_paired_deltas.csv, scaling_fits.csv, scaling_*.png/svg, methods.json.
"""
# from 代码/step_nl4_report_v1.py
import argparse
import json
from pathlib import Path

import numpy as np

from common import DEFAULT_ROOT, MODELS, reference_rho
from head_stats import (METRICS, NS, describe, fork_data, fork_labels, fork_statistics, nested_weights,
                        step_statistics, writecsv)

ARCHES = ('mlp', 'tf1')
SEED = 20261107
LABELS = ('7k', '14k', 'max')
GROUPS = tuple(label+'_'+phase for label in LABELS for phase in ('native', 'equal'))


def scaling_fits(draws, sizes):
    """Two predeclared exponents, two fitted coefficients, three observed sizes.

    No data-dependent exponent selection or clipping. The 100k prediction is an
    extrapolation, conditional on each form and on the already fitted heads.
    """
    result, curves = [], {}
    sizes = np.asarray(sizes, float)
    for arch in ARCHES:
        for N in NS:
            for metric in ('kappa_over_rho_matched', 'kappa_over_rho_exp10'):
                index = METRICS.index(metric)
                y = np.stack([draws['macro', label+'_equal', arch, N][:, index] for label in LABELS], -1)
                for exponent in (.5, 1.):
                    x = np.power(sizes/7000, -exponent)
                    design = np.column_stack((np.ones(3), x))
                    coef = y @ np.linalg.pinv(design).T
                    a, b = coef[:, 0], coef[:, 1]
                    pred100 = a+b*(100000/7000)**(-exponent)
                    rmse = np.sqrt(np.square(y-coef @ design.T).mean(-1))
                    # Saturation: fitted absolute gain per doubling below .01 (a descriptive definition).
                    sat = 7000*(max(0., -b[0])*(1-2**(-exponent))/.01)**(1/exponent) if b[0] < 0 else None
                    result.append(dict(arch=arch, N=N, metric=metric, form=f'a+b*(n/7000)^(-{exponent})', exponent=exponent,
                        asymptote=float(a[0]), coefficient=float(b[0]), rmse=float(rmse[0]),
                        saturation_gain_per_doubling_threshold=.01, saturation_n=sat, increasing=bool(b[0] < 0),
                        prediction_100k=float(pred100[0]), prediction_100k_lo95=float(np.quantile(pred100[1:], .025)),
                        prediction_100k_hi95=float(np.quantile(pred100[1:], .975)), extrapolation=True))
                    curves[arch, N, metric, exponent] = (a, b)
    return result, curves


def plot_curves(out, boot, sizes):
    _, curves = scaling_fits(boot, sizes)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for metric, title in [('kappa_over_rho_matched', 'Matched Rho'), ('kappa_over_rho_exp10', 'Experiment 10 Rho')]:
        fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
        index = METRICS.index(metric)
        for ax, N in zip(axes.flat, NS):
            for arch, color in [('mlp', '#3366aa'), ('tf1', '#cc6633')]:
                y = np.stack([boot['macro', s+'_equal', arch, N][:, index] for s in LABELS], -1)
                lo, hi = np.quantile(y[1:], [.025, .975], axis=0)
                ax.plot(sizes, y[0], '-o', color=color, label=arch.upper()+' Equal Updates')
                ax.fill_between(sizes, lo, hi, color=color, alpha=.16)
                native = [boot['macro', s+'_native', arch, N][0, index] for s in LABELS]
                ax.plot(sizes, native, ':s', color=color, alpha=.65, label=arch.upper()+' Native One Pass')
                xx = np.geomspace(sizes[0], 100000, 150)
                aa, bb = curves[arch, N, metric, .5]
                ax.plot(xx, aa[0]+bb[0]*(xx/7000)**(-.5), '--', color=color, alpha=.65)
            ax.axvline(sizes[-1], color='gray', lw=.8)
            ax.text(.98, .02, 'Right of gray line: extrapolation', ha='right', transform=ax.transAxes, fontsize=8)
            ax.set_xscale('log')
            ax.set_xticks([*sizes, 100000])
            ax.set_xticklabels(['7k', '14k', f'{sizes[-1]:,}', '100k'])
            ax.set_title(f'N={N}')
            ax.grid(alpha=.2)
            ax.set_ylabel('Kappa / Rho')
            ax.set_xlabel('TRAIN Sequences, Five-Model Total')
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', ncol=4, fontsize=8, bbox_to_anchor=(.5, .003))
        fig.suptitle(title+': Nested Prompt/Fork 95% CI')
        fig.tight_layout(rect=(0, .04, 1, .96))
        stem = 'scaling_'+('matched' if metric.endswith('matched') else 'exp10')
        for ext in ('png', 'svg'):
            fig.savefig(out/(stem+'.'+ext), dpi=180)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    p.add_argument('--rho', type=Path, required=True, help='experiment-10 rho.csv')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--draws', type=int, default=2000)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    curve = a.root/'step/nl4-v1'
    old = a.root/'step/nl-v1'
    audit = json.loads((curve/'pool-audit.json').read_text())
    sizes = [audit['actual_train_totals'][s] for s in LABELS]
    assignments = json.loads((a.root/'clean/split.json').read_text())['assignments']
    reference = reference_rho(a.rho, NS)
    prompts = set()
    for model in MODELS:
        ix = np.load(old/'inputs'/model/'fork/index.npz')
        prompts.update(map(str, ix['prompts'][ix['pid'][~ix['train']]]))
        prompts.update(r['id'] for r in map(json.loads, (curve/'inputs'/model/'test.jsonl').read_text().splitlines()))
    prompts = sorted(prompts)
    assert all(assignments[s] == 'test' for s in prompts)
    outer = np.random.default_rng(SEED).integers(len(prompts), size=(a.draws, len(prompts)))
    boot, stepboot, scores, steps = {}, {}, [], []
    for model in MODELS:
        inp = old/'inputs'/model
        info = json.loads((old/model/'method.json').read_text())
        ix = np.load(inp/'fork/index.npz')
        groupdata = {}
        for group in GROUPS:
            label, phase = group.split('_')
            stage = curve/'jobs'/(model+'-'+label)/phase
            indices, values = fork_data(stage, ARCHES)
            np.testing.assert_array_equal(indices, np.flatnonzero(~ix['train']))
            groupdata[group] = (indices, values)
        indices = next(iter(groupdata.values()))[0]
        weights_all = nested_weights(ix['prompts'][ix['pid'][indices]].astype(str), prompts, outer, SEED)
        for ni, N in enumerate(NS):
            valid, selected, q, w, targets = fork_labels(inp/'fork', ni, indices, info['L'])
            predictions = {(g, arch): values[arch][valid, ni] for g, (_, values) in groupdata.items() for arch in ARCHES}
            estimates = fork_statistics(q, w, targets, predictions, weights_all[:, valid], info['E'], info['k'], reference[model, N])
            for (group, arch), values in estimates.items():
                boot[model, group, arch, N] = values
                scores.append(dict(model=model, group=group, arch=arch, N=N, states=len(selected),
                                   prompts=len(set(ix['pid'][selected])), **describe(values, METRICS)))
            print(model, 'fork', N, flush=True)
        del groupdata
        paths = sorted((curve/'jobs'/(model+'-7k')/'native/step').glob('*.npz'))
        seq_pid = [path.stem.rsplit('_s', 1)[0] for path in paths]
        weights = nested_weights(seq_pid, prompts, outer, SEED+100)
        for ni, N in enumerate(NS):
            metadata = None
            for group in GROUPS:
                label, phase = group.split('_')
                gpaths = sorted((curve/'jobs'/(model+'-'+label)/phase/'step').glob('*.npz'))
                assert [p.name for p in gpaths] == [p.name for p in paths]
                vals, meta = step_statistics(gpaths, info, ni, weights, ARCHES, metadata)
                metadata = metadata or meta
                for arch, values in vals.items():
                    stepboot[model, group, arch, N] = values
                    steps.append(dict(model=model, group=group, arch=arch, N=N, sequences=len(gpaths), **describe(values, METRICS[7:])))
            print(model, 'step', N, flush=True)
    for store in (boot, stepboot):
        for group in GROUPS:
            for arch in ARCHES:
                for N in NS:
                    store['macro', group, arch, N] = np.mean([store[m, group, arch, N] for m in MODELS], axis=0)
    deltas, stepdeltas = [], []
    comparisons = [(LABELS[i+1]+'_'+phase, LABELS[i]+'_'+phase, 'adjacent_data') for phase in ('native', 'equal') for i in range(2)]
    comparisons.extend((label+'_equal', label+'_native', 'extra_updates') for label in LABELS)
    for model in (*MODELS, 'macro'):
        for arch in ARCHES:
            for N in NS:
                if model == 'macro':
                    for group in GROUPS:
                        label, phase = group.split('_')
                        scores.append(dict(model=model, group=group, arch=arch, N=N, train_sequences=audit['actual_train_totals'][label],
                                           **describe(boot[model, group, arch, N], METRICS)))
                        steps.append(dict(model=model, group=group, arch=arch, N=N, **describe(stepboot[model, group, arch, N], METRICS[7:])))
                for candidate, baseline, effect in comparisons:
                    common = dict(model=model, arch=arch, N=N, candidate=candidate, baseline=baseline, effect=effect)
                    deltas.append(dict(**common, **describe(boot[model, candidate, arch, N]-boot[model, baseline, arch, N], METRICS)))
                    stepdeltas.append(dict(**common, **describe(stepboot[model, candidate, arch, N]-stepboot[model, baseline, arch, N], METRICS[7:])))
    writecsv(a.out/'fork_scores.csv', scores)
    writecsv(a.out/'step_scores.csv', steps)
    writecsv(a.out/'paired_deltas.csv', deltas)
    writecsv(a.out/'step_paired_deltas.csv', stepdeltas)
    fits, _ = scaling_fits(boot, sizes)
    writecsv(a.out/'scaling_fits.csv', fits)
    np.savez_compressed(a.out/'bootstrap.npz', keys=np.asarray([list(k) for k in boot], str), values=np.stack(list(boot.values())))
    plot_curves(a.out, boot, sizes)
    (a.out/'methods.json').write_text(json.dumps(dict(draws=a.draws, seed=SEED, sizes=sizes, groups=GROUPS, prompt_pool=len(prompts),
        aggregation='equal mean of per-model metrics; layers equally weighted inside a model; no clipping',
        bootstrap='shared outer TEST prompt draws across groups/models/N; resample fork points within each sampled prompt occurrence; step: resample sequences within prompt',
        fits='predeclared alpha=.5 and 1; OLS on three equal-update points; 100k is extrapolation'), indent=2)+'\n')


if __name__ == '__main__':
    main()
