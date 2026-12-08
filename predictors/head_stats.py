"""Fork and step statistics for the streaming heads, with the nested prompt -> fork bootstrap.

On the experiment-10 forks every TEST state has K=8 sampled branches. With
q8 the per-expert branch frequency and W the trace of the within-state branch
variance:

    B = trace Var(q8, ddof=1) - W/8          (between-state signal)
    D = mean ||p - q8||^2 - W/8              (noise-corrected prediction error)
    kappa = (B - D) / (B + W)                (captured predictable variance)
    kappa / rho_matched = (B - D) / B
    kappa / rho_exp10   = kappa / frozen experiment-10 rho(N)

Row 0 of every weight matrix is the point estimate; rows 1.. are bootstrap
draws. All candidates share every draw, so paired differences are exact.
"""
# from 代码/step_nl3_report_v1.py (helpers shared by the nl3, nl4, arch and distill reports)
import csv
import hashlib

import numpy as np

import scorer

NS = (1, 2, 4, 16)
OLD_NS = (1, 2, 4, 8, 16, 32, 64)  # horizon axis of the experiment-10 fork arrays
METRICS = ('B', 'W', 'D', 'rho_matched', 'kappa', 'kappa_over_rho_matched',
           'kappa_over_rho_exp10', 'brier', 'recall_1k', 'recall_2k', 'recall_4k', 'recall_8k')


def writecsv(path, rows):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def nested_weights(pid, prompts, prompt_draws, seed):
    """Each sampled prompt occurrence independently resamples its own children.

    Child counts are kept per occurrence; an absent model/N child contributes
    zero. Row zero is the original point estimate, not a bootstrap draw.
    """
    pid = np.asarray(pid)
    pools = [np.flatnonzero(pid == p) for p in prompts]
    out = np.zeros((len(prompt_draws)+1, len(pid)), np.float64)
    out[0] = 1
    rng = np.random.default_rng(seed)
    for b, draw in enumerate(prompt_draws, 1):
        for index in draw:
            pool = pools[index]
            if len(pool):
                chosen = pool[rng.integers(len(pool), size=len(pool))]
                np.add.at(out[b], chosen, 1)
    assert np.all(out.sum(-1) > 1)
    return out


def components(q, within, weights):
    """Unclipped trace ANOVA, including the sample-variance ddof=1 correction."""
    q = q.reshape(len(q), -1).astype(np.float64)
    n = weights.sum(-1)
    mean = weights @ q/n[:, None]
    var = (weights @ np.square(q).sum(-1)-n*np.square(mean).sum(-1))/(n-1)
    W = weights @ within.sum(-1)/n
    return var-W/8, W


def describe(values, names):
    out = {}
    assert np.isfinite(values).all()
    for i, name in enumerate(names):
        out[name] = float(values[0, i])
        lo, hi = np.quantile(values[1:, i], [.025, .975])
        out[name+'_lo95'] = float(lo)
        out[name+'_hi95'] = float(hi)
    return out


def fork_data(base, arches):
    """Concatenate per-prompt fork prediction files (index + one array per arch), sorted by index."""
    indices, values = [], {a: [] for a in arches}
    for path in sorted((base/'fork').glob('*.npz')):
        with np.load(path) as z:
            indices.extend(z['index'])
            for a in arches:
                values[a].append(z[a])
    assert len(indices) and len(indices) == len(set(indices))
    order = np.argsort(indices)
    return np.asarray(indices)[order], {a: np.concatenate(v)[order] for a, v in values.items()}


def fork_statistics(q, within, targets, pred, weights, E, k, reference):
    B, W = components(q, within, weights)
    n = weights.sum(-1)
    results = {}
    for key, p in pred.items():
        p = p.astype(np.float32)
        mse = np.square(p.astype(np.float64)-q).sum((-1, -2))
        D = weights @ mse/n-W/8
        order = np.argsort(-p, axis=-1, kind='stable')
        # The literal archived branches go through the frozen scorer.
        scored = scorer.score(np.repeat(p[:, None], 8, axis=1).reshape(-1, E), targets.reshape(-1, k))
        scored = scored.reshape(len(p), 8, p.shape[1], 3).mean((1, 2))
        recalls = np.stack([np.take_along_axis(q, order[..., :min(k*b, E)], -1).sum(-1).mean(-1)/k
                            for b in (1, 2, 4, 8)], -1)
        np.testing.assert_allclose(scored[:, 1], recalls[:, 0], atol=1e-7)
        brier = weights @ scored[:, 0]/n
        np.testing.assert_allclose(brier, (D+W)/(p.shape[1]*E), atol=3e-8)
        kap = (B-D)/(B+W)
        results[key] = np.column_stack((B, W, D, B/(B+W), kap, (B-D)/B, kap/reference,
                                        brier, weights @ recalls/n[:, None]))
    return results


def step_statistics(paths, info, ni, weights, arches, expected=None):
    """Brier and recall@{1,2,4,8}k on the seeded TEST step positions (single realization)."""
    E, k, L = info['E'], info['k'], info['L']
    stats = {a: [] for a in arches}
    counts, metadata = [], []
    for path in paths:
        with np.load(path) as z:
            mask = z['valid'][:, ni]
            target = z['target'][mask, ni]
            metadata.append((path.name, hashlib.sha256(z['target'].tobytes()+z['valid'].tobytes()+z['t'].tobytes()).hexdigest()))
            counts.append(int(mask.sum())*L)
            for a in arches:
                p = z[a][mask, ni].astype(np.float32)
                result = scorer.score(p.reshape(-1, E), target.reshape(-1, k))
                order = np.argsort(-p, axis=-1, kind='stable')
                recall = [((order[..., :min(k*b, E), None] == target[..., None, :]).any(-1).sum(-1)/k).sum()
                          for b in (1, 2, 4, 8)]
                np.testing.assert_allclose(recall[0], result[:, 1].sum(), atol=1e-7)
                stats[a].append([result[:, 0].sum(), *recall])
    if expected is not None:
        assert metadata == expected
    denom = weights @ np.asarray(counts)
    assert (denom > 0).all()
    return {a: weights @ np.asarray(v)/denom[:, None] for a, v in stats.items()}, metadata


def fork_labels(inputs, ni, indices, L):
    """Branch frequencies, within-state variance and literal branch top-k for one horizon.

    inputs: the <root>/step/nl-v1/inputs/<model>/fork folder (see nonlinear_inputs.py).
    Returns the valid mask over ``indices`` and the arrays restricted to it.
    """
    ix = np.load(inputs/'index.npz')
    counts = np.load(inputs/'counts.npy', mmap_mode='r')
    within = np.load(inputs/'within.npy', mmap_mode='r')
    literal = np.load(inputs/'targets.npy', mmap_mode='r')
    old = OLD_NS.index(NS[ni])
    valid = ix['valid'][indices, old]
    selected = indices[valid]
    q = counts[selected, old].astype(np.float64)/8
    w = within[selected, old].astype(np.float64)
    labels = literal[selected, ni].astype(np.int64)
    # Independently verify every literal branch marginal, with expert ids.
    recon = np.zeros_like(q, dtype=np.uint8)
    for b in range(8):
        np.add.at(recon, (np.arange(len(q))[:, None, None], np.arange(L)[None, :, None], labels[:, b]), 1)
    np.testing.assert_array_equal(recon, counts[selected, old])
    return valid, selected, q, w, labels


def test_prompt_pool(inputs_root, models, step_rows=None):
    """Union of TEST prompt ids over the fork cohorts (and optional step TEST rows) of all models."""
    pool = set()
    for model in models:
        with np.load(inputs_root/model/'fork/index.npz') as ix:
            pool.update(map(str, ix['prompts'][ix['pid'][~ix['train']]]))
        if step_rows is not None:
            pool.update(r['id'] for r in step_rows(model) if r['split'] == 'test')
    return sorted(pool)
