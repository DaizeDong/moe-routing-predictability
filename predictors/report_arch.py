#!/usr/bin/env python3
"""Score the searched architectures against the frozen nl3 TF1 head and write the registry (CPU).

Per model and N in {1, 2, 4, 16}: the selected architecture ('arch') and the
frozen nl3 TF1 head ('nl3_tf1', from the immutable stream_heads.py fork
predictions and the arch_baseline.py step bank) on identical TEST forks and the
600 TEST step sequences. 2,000 shared outer TEST-prompt draws (seed 20261108);
fork points (or sequences) are resampled within each drawn prompt occurrence.
The blog's "Architecture Search" row is paired_deltas.csv, model macro.
Also writes best_arch.json, the loader registry used by distill.py
(architecture, model dimensions, checkpoint path relative to --root, sha256).
"""
# from 代码/step_arch_report_v1.py
import argparse
import json
from pathlib import Path

import numpy as np

import scorer
from common import DEFAULT_ROOT, MODELS, attention_implementation, reference_rho, sha
from head_stats import METRICS, NS, describe, fork_labels, fork_statistics, nested_weights, writecsv

SEED = 20261108


def resolved_layers(layers, mode):
    if mode == 'last':
        return []
    if mode in ('four', 'nl3'):
        selected = set(layers[len(layers)*j//4] for j in (1, 2, 3))
        if mode == 'nl3':
            selected.add(layers[-1])
        return sorted(selected)
    if mode == 'all':
        return layers
    return layers[::int(mode[5:])]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    p.add_argument('--rho', type=Path, required=True, help='experiment-10 rho.csv')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--draws', type=int, default=2000)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    original = a.root/'step/nl-v1'
    jobs = a.root/'step/arch-v1/jobs'
    banks = a.root/'step/arch-v1/baseline'
    assignments = json.loads((a.root/'clean/split.json').read_text())['assignments']
    reference = reference_rho(a.rho, NS)
    pool = set()
    for m in MODELS:
        ix = np.load(original/'inputs'/m/'fork/index.npz')
        pool.update(map(str, ix['prompts'][ix['pid'][~ix['train']]]))
        rows = [json.loads(s) for s in (original/'inputs'/m/'inputs.jsonl').read_text().splitlines()]
        assert all(assignments[r['id']] == r['split'] for r in rows)
        pool.update(r['id'] for r in rows if r['split'] == 'test')
    pool = sorted(pool)
    draws = np.random.default_rng(SEED).integers(len(pool), size=(a.draws, len(pool)))
    scores, deltas, steps, step_delta, search = [], [], [], [], []
    configs = {str(N): {} for N in NS}
    boot, stepboot = {}, {}
    for m in MODELS:
        bank = banks/m
        inp = original/'inputs'/m
        ix = np.load(inp/'fork/index.npz')
        for ni, N in enumerate(NS):
            base = jobs/f'{m}-N{N}'
            info = json.loads((base/'info.json').read_text())
            sel = json.loads((base/'selected.json').read_text())
            final_training = json.loads((base/'final/score-8.json').read_text())
            assert final_training['updates'] == 11200 and final_training['epochs'] == 8
            configs[str(N)][m] = dict(architecture=sel['spec'], model_dimensions=info,
                checkpoint=(base/'final/checkpoint.pt').relative_to(a.root).as_posix(),
                checkpoint_sha256=sha(base/'final/checkpoint.pt'),
                feature_layers=resolved_layers(info['layers'] if sel['spec']['source'] == 'nl3' else info.get('hidden_layers', info['layers']), sel['spec']['source']),
                teacher=dict(repo_id=MODELS[m], dtype='bfloat16', attention_implementation=attention_implementation(m)),
                training=dict(seed=SEED, optimizer='AdamW', lr=2e-4, weight_decay=.01, passes=8, updates=11200,
                    positions_per_sequence=32, microbatch=final_training['microbatch'], gradient_clip_norm=1.,
                    loss='BCE with logits, mean over experts/layers and valid positions; one update per sequence'))
            for stage in sel['stages']:
                for fidelity in ('coarse', 'refined'):
                    for r in stage[fidelity]:
                        search.append(dict(model=m, N=N, stage=stage['stage'], fidelity=fidelity,
                                           validation_brier=r['validation_brier'], epochs=r['epochs'], parameters=r['parameters'], **r['spec']))
            indices, pred = [], {k: [] for k in ('arch', 'nl3_tf1')}
            for path in sorted((base/'fork').glob('*.npz')):
                with np.load(path) as z:
                    indices.extend(z['index'])
                    for key in pred:
                        pred[key].append(z[key])
            order = np.argsort(indices)
            indices = np.asarray(indices)[order]
            np.testing.assert_array_equal(indices, np.flatnonzero(~ix['train']))
            pred = {key: np.concatenate(values)[order] for key, values in pred.items()}
            # The baseline is the immutable nl3 fork archive at the same horizon, independent of the
            # selected architecture (a joint capture with context 128 changes the LM-head grouping).
            oldidx, oldpred = [], []
            for path in sorted((original/m/'full/fork').glob('*.npz')):
                with np.load(path) as z:
                    oldidx.extend(z['index'])
                    oldpred.append(z['tf1'][:, ni])
            oo = np.argsort(oldidx)
            np.testing.assert_array_equal(np.asarray(oldidx)[oo], indices)
            pred['nl3_tf1'] = np.concatenate(oldpred)[oo]
            valid, selected, q, w, labels = fork_labels(inp/'fork', ni, indices, info['L'])
            pid = ix['prompts'][ix['pid'][indices]].astype(str)
            weights = nested_weights(pid, pool, draws, SEED)[:, valid]
            stats = fork_statistics(q, w, labels, {key: v[valid] for key, v in pred.items()}, weights, info['E'], info['k'], reference[m, N])
            for key, val in stats.items():
                boot[m, N, key] = val
                scores.append(dict(model=m, N=N, arch=key, states=len(q), prompts=len(set(pid[valid])),
                                   rho_exp10=reference[m, N], **describe(val, METRICS)))
            deltas.append(dict(model=m, N=N, **describe(stats['arch']-stats['nl3_tf1'], METRICS)))
            # All 600 TEST sequences at seed-identical positions; children are sequences.
            paths = sorted((base/'step').glob('*.npz'))
            seqpid = [path.stem.rsplit('_s', 1)[0] for path in paths]
            weights = nested_weights(seqpid, pool, draws, 20261208)
            total, vals = [], {key: [] for key in pred}
            for path in paths:
                with np.load(path) as z, np.load(bank/'step'/path.name) as frozen:
                    np.testing.assert_array_equal(z['t'], frozen['t'])
                    mask = z['valid']
                    target = z['target'][mask].astype(int)
                    total.append(int(mask.sum())*info['L'])
                    for key in vals:
                        probs = (frozen['tf1'][:, ni][mask] if key == 'nl3_tf1' else z[key][mask]).astype(np.float32)
                        sc = scorer.score(probs.reshape(-1, info['E']), target.reshape(-1, info['k']))
                        rank = np.argsort(-probs, axis=-1, kind='stable')
                        recalls = [((rank[..., :min(info['k']*b, info['E']), None] == target[..., None, :]).any(-1).sum(-1)/info['k']).sum()
                                   for b in (1, 2, 4, 8)]
                        vals[key].append([sc[:, 0].sum(), *recalls])
            denominator = weights @ np.asarray(total)
            for key, value in vals.items():
                value = weights @ np.asarray(value)/denominator[:, None]
                stepboot[m, N, key] = value
                steps.append(dict(model=m, N=N, arch=key, sequences=len(paths), **describe(value, METRICS[7:])))
            step_delta.append(dict(model=m, N=N, **describe(stepboot[m, N, 'arch']-stepboot[m, N, 'nl3_tf1'], METRICS[7:])))
            print('scored', m, N, flush=True)
    for N in NS:
        for key in ('arch', 'nl3_tf1'):
            boot['macro', N, key] = np.mean([boot[m, N, key] for m in MODELS], axis=0)
            stepboot['macro', N, key] = np.mean([stepboot[m, N, key] for m in MODELS], axis=0)
            scores.append(dict(model='macro', N=N, arch=key, **describe(boot['macro', N, key], METRICS)))
            steps.append(dict(model='macro', N=N, arch=key, sequences=3000, **describe(stepboot['macro', N, key], METRICS[7:])))
        deltas.append(dict(model='macro', N=N, **describe(boot['macro', N, 'arch']-boot['macro', N, 'nl3_tf1'], METRICS)))
        step_delta.append(dict(model='macro', N=N, **describe(stepboot['macro', N, 'arch']-stepboot['macro', N, 'nl3_tf1'], METRICS[7:])))
    writecsv(a.out/'fork_scores.csv', scores)
    writecsv(a.out/'paired_deltas.csv', deltas)
    writecsv(a.out/'step_scores.csv', steps)
    writecsv(a.out/'step_paired_deltas.csv', step_delta)
    writecsv(a.out/'search.csv', search)
    (a.out/'best_arch.json').write_text(json.dumps(dict(schema_version=1, status='complete',
        loader='arch_search.load_architecture(config_path, model, horizon, root, device, load_weights=False)', horizons=configs,
        selection='per checkpoint and horizon; TRAIN-prompt-held-out Brier; final full 7,000 TRAIN refit'), indent=2)+'\n')
    (a.out/'methods.json').write_text(json.dumps(dict(draws=a.draws, seed=SEED, models=list(MODELS), horizons=NS,
        bootstrap='shared outer TEST prompt draws; resample fork points or sequences within every prompt occurrence; candidates and baseline paired',
        macro='equal-model arithmetic mean of metrics',
        stage_policy='12 depth/width including MLP, 12 hidden/top50, 3 context, 4 router/KV; four passes each; top three refined to eight; final architecture refit for eight passes on all 1,400 TRAIN sequences per model'), indent=2)+'\n')


if __name__ == '__main__':
    main()
