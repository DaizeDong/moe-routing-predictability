"""Frozen scorer and fork-based captured share with prompt-clustered bootstraps.

Step scorer (single realization, unmasked binary expert targets): the input
p [positions, experts] holds activation probabilities, not weights summing to
one; the target is the integer top-k IDs. Brier averages over experts, recall
over the k selections. Prediction top-k ties use stable ascending expert ID.

Fork scoring against K = 8 archived branches:

    B = trace Var(q8, ddof=1) - W/8          (between-state variance, unclipped)
    D = mean ||p - q8||^2 - W/8              (noise-corrected squared error)
    kappa (captured share) = (B - D)/B = 1 - (mean ||p - q8||^2 - W/K)/B
    R^2 (explained share)  = (B - D)/(B + W) = rho * kappa

Naming note: the research scripts call (B - D)/(B + W) "kappa" and
(B - D)/B "kappa_over_rho_matched" (or "capture"). The blog and this package
call (B - D)/B the captured share kappa. fork_statistics() returns both under
explicit names.
"""
import numpy as np

HORIZONS = (1, 2, 4, 8, 16, 32, 64)
SEGMENTS = ('early', 'middle', 'late')
FORK_METRICS = ('B', 'W', 'D', 'rho_matched', 'r2', 'kappa', 'r2_over_rho_reference',
                'brier', 'recall_1k', 'recall_2k', 'recall_4k', 'recall_8k')


# from 代码/step_scorer_v1.py
def score(p, target):
    """Per-position [Brier, recall@k, precision@k] (recall equals precision here).

    p [positions, experts] in [0, 1]; target [positions, k] distinct expert IDs.
    """
    p = np.asarray(p, dtype=np.float32)
    assert p.ndim == 2 and target.ndim == 2 and len(p) == len(target)
    assert np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()
    assert (np.diff(np.sort(target, axis=1), axis=1) != 0).all()
    k = target.shape[1]
    chosen = np.argsort(-p, axis=1, kind='stable')[:, :k]
    hit = (chosen[:, :, None] == target[:, None, :]).any(axis=2).sum(axis=1)
    brier = (np.square(p, dtype=np.float64).sum(axis=1)
             - 2*np.take_along_axis(p, target, axis=1).sum(axis=1) + k)/p.shape[1]
    recall = hit.astype(np.float64)/k
    return np.column_stack((brier, recall, recall))


# from 代码/step_scorer_v1.py
def cluster_sums(values, prompt_index, count):
    """Per-prompt sums of per-position values plus the position count (last column)."""
    out = np.zeros((count, values.shape[1]+1), dtype=np.float64)
    np.add.at(out[:, :-1], prompt_index, values)
    np.add.at(out[:, -1], prompt_index, 1)
    return out


# from 代码/step_scorer_v1.py
def paired_ci(candidate, baseline, seed=20261105, draws=1000):
    """Paired prompt-cluster bootstrap 95% CI of the per-position mean difference.

    candidate and baseline are cluster_sums() outputs on identical positions.
    """
    assert candidate.shape == baseline.shape
    np.testing.assert_array_equal(candidate[:, -1], baseline[:, -1])
    use = candidate[:, -1] > 0
    c, b = candidate[use], baseline[use]
    delta = c[:, :-1] - b[:, :-1]
    rng = np.random.default_rng(seed)
    values = np.empty((draws, delta.shape[1]))
    for i in range(draws):
        chosen = rng.integers(0, len(c), len(c))
        values[i] = delta[chosen].sum(axis=0)/c[chosen, -1].sum()
    return np.quantile(values, [.025, .975], axis=0)


# from 代码/step_nl3_report_v1.py
def shared_prompt_draws(prompt_pool, draws=2000, seed=20261107):
    """Outer prompt draws shared by every model and candidate (preserves pairing)."""
    return np.random.default_rng(seed).integers(len(prompt_pool), size=(draws, len(prompt_pool)))


# from 代码/step_nl3_report_v1.py
def nested_weights(pid, prompts, prompt_draws, seed):
    """Prompt -> fork (or sequence) nested bootstrap weights [draws+1, items].

    Each sampled prompt occurrence independently resamples its own children.
    Child counts are retained per occurrence; an absent child contributes zero.
    Row zero gives the original point estimate, not a bootstrap draw.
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


# from 代码/step_sig1_exact_v1.py
def cluster_weights(names, pool, draws, seed=20261107):
    """Flat prompt-cluster bootstrap weights [draws+1, items]; pool must be sorted."""
    pid = np.searchsorted(pool, names)
    rng = np.random.default_rng(seed)
    counts = np.zeros((draws+1, len(pool)), np.float64)
    counts[0] = 1
    for i in range(1, draws+1):
        counts[i] = np.bincount(rng.integers(len(pool), size=len(pool)), minlength=len(pool))
    return counts[:, pid]


# from 代码/step_nl3_report_v1.py
def components(q, within, weights):
    """Unclipped trace ANOVA, including the sample-variance ddof=1 correction.

    q [states, L, E] branch means, within [states, L] within-branch variance
    traces, weights [draws+1, states]. Returns B and W per draw.
    """
    q = q.reshape(len(q), -1).astype(np.float64)
    n = weights.sum(-1)
    mean = weights @ q/n[:, None]
    var = (weights @ np.square(q).sum(-1) - n*np.square(mean).sum(-1))/(n-1)
    W = weights @ within.sum(-1)/n
    return var - W/8, W


# from 代码/step_nl3_report_v1.py (fork_statistics)
def fork_statistics(q, within, targets, pred, weights, E, k, reference):
    """Fork-level metrics per draw for each predictor in pred.

    q [states, L, E] branch means, within [states, L], targets [states, 8, L, k]
    literal branch top-k IDs, pred {name: [states, L, E]} probabilities,
    weights [draws+1, states], reference = frozen experiment-10 rho for this
    model and lead. Returns {name: [draws+1, len(FORK_METRICS)]}.
    """
    B, W = components(q, within, weights)
    n = weights.sum(-1)
    results = {}
    for key, p in pred.items():
        p = p.astype(np.float32)
        mse = np.square(p.astype(np.float64) - q).sum((-1, -2))
        D = weights @ mse/n - W/8
        order = np.argsort(-p, axis=-1, kind='stable')
        # Literal archived branches go through the frozen scorer.
        scored = score(np.repeat(p[:, None], 8, axis=1).reshape(-1, E), targets.reshape(-1, k))
        scored = scored.reshape(len(p), 8, p.shape[1], 3).mean((1, 2))
        recalls = np.stack([np.take_along_axis(q, order[..., :min(k*b, E)], -1).sum(-1).mean(-1)/k
                            for b in (1, 2, 4, 8)], -1)
        np.testing.assert_allclose(scored[:, 1], recalls[:, 0], atol=1e-7)
        brier = weights @ scored[:, 0]/n
        np.testing.assert_allclose(brier, (D+W)/(p.shape[1]*E), atol=3e-8)
        r2 = (B-D)/(B+W)
        results[key] = np.column_stack((B, W, D, B/(B+W), r2, (B-D)/B, r2/reference,
                                        brier, weights @ recalls/n[:, None]))
    return results


# from 代码/step_sig1_exact_v1.py (stats)
def fork_kappa(q, w, scores, weights, reference, components_bw=None):
    """Captured share from per-state scorer outputs.

    scores [states, 1 + extra]: column 0 is the noise-corrected D per state,
    remaining columns are passed through as weighted means. Returns per draw
    [B, W, D, rho, r2, kappa = 1 - D/B, r2/reference, extras...].
    """
    n = weights.sum(-1)
    if components_bw is None:
        flat = q.reshape(len(q), -1)
        mu = weights @ flat/n[:, None]
        V = (weights @ np.square(flat).sum(-1) - n*np.square(mu).sum(-1))/(n-1)
        W = weights @ w/n
        B = V - W/8
    else:
        B, W = components_bw
    S = weights @ scores/n[:, None]
    D = S[:, 0]
    r2 = (B-D)/(B+W)
    return np.column_stack([B, W, D, B/(B+W), r2, 1-D/B, r2/reference, S[:, 1:]])


# from 代码/step_nl3_report_v1.py
def describe(values, names):
    """Point estimate (row 0) and percentile 95% CI (rows 1..) per metric column."""
    out = {}
    assert np.isfinite(values).all()
    for i, name in enumerate(names):
        out[name] = float(values[0, i])
        lo, hi = np.quantile(values[1:, i], [.025, .975])
        out[name+'_lo95'] = float(lo)
        out[name+'_hi95'] = float(hi)
    return out


# from 代码/step_nl3_report_v1.py (step_statistics, scoring core without file I/O)
def step_statistics(sequences, weights, E, k, L):
    """Pooled step-level Brier and recall@{1,2,4,8}k per draw.

    sequences: list of (p [T, L, E], target [T, L, k]) per test sequence, in
    the same order as the columns of weights [draws+1, sequences]. Each
    position-layer pair counts once.
    """
    stats, counts = [], []
    for p, target in sequences:
        p = p.astype(np.float32)
        result = score(p.reshape(-1, E), target.reshape(-1, k))
        order = np.argsort(-p, axis=-1, kind='stable')
        recall = [((order[..., :min(k*b, E), None] == target[..., None, :]).any(-1).sum(-1)/k).sum()
                  for b in (1, 2, 4, 8)]
        np.testing.assert_allclose(recall[0], result[:, 1].sum(), atol=1e-7)
        stats.append([result[:, 0].sum(), *recall])
        counts.append(len(p)*L)
    denom = weights @ np.asarray(counts)
    assert (denom > 0).all()
    return weights @ np.asarray(stats)/denom[:, None]
