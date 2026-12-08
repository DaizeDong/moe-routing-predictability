"""Fork estimator for the predictability ceiling rho(N), best recall and routing memory.

Every fork state has K = 8 sampled continuations (branches) of the same prefix.
For each lead N the routed top-k set of each branch becomes a binary expert
indicator y[b, layer, expert]. The branch mean q estimates the conditional
routing distribution, the within-branch variance W is irreducible noise, and a
prompt-weighted one-way ANOVA gives the between-state variance

    sigma_b^2 = Var(q) - sigma_w^2 / K   (never clipped at zero),
    rho = sigma_b^2 / (sigma_b^2 + sigma_w^2).

All confidence intervals resample whole prompts (every fork point of a prompt
moves together) with a fixed seed.

Two code paths are kept:
  * Experiment 10 (five chat models): functions in the first part, taken from
    结果/10-逐步预测上限/analyze.py.
  * Newer models (experiment 14): per-state variants in the second part, taken
    from 代码/e14_statistics.py. They use a multinomial prompt bootstrap over
    states and a separate exponential memory fit.
"""
import numpy as np
from scipy.special import xlogy

SEED = 20261107
HORIZONS = (0, 1, 2, 4, 8, 16, 32, 64)
TARGETS = (*HORIZONS, 'window64')
BUDGETS = (1, 2, 4, 8)
K_BRANCHES = 8


# ---------------------------------------------------------------------------
# Experiment 10 estimators
# ---------------------------------------------------------------------------

# from 结果/10-逐步预测上限/analyze.py
def dense(ids, experts):
    """Top-k expert IDs [..., k] -> binary indicator [..., experts] (float64)."""
    y = np.zeros((*ids.shape[:-1], experts), np.float64)
    np.put_along_axis(y, ids.astype(np.int64), 1., axis=-1)
    return y


# from 结果/10-逐步预测上限/analyze.py
def branch_stats(y, k, budgets=BUDGETS):
    """Per-fork branch statistics.

    y is [K, L, E], binary or mean binary window occupancy, so q sums to k.
    Returns q [L, E], the within-branch variance trace [L], the plug-in best
    recall Recall* at budgets m*k [L, len(budgets)] and the honest
    leave-one-branch-out (LOBO) recall [L, len(budgets)].
    """
    q = y.mean(0)
    within = y.var(0, ddof=1).sum(-1)
    order = np.argsort(-q, axis=-1, kind='stable')
    recalls = np.stack([np.take_along_axis(q, order[:, :min(m*k, q.shape[-1])], -1).sum(-1)/k
                        for m in budgets], -1)
    # Honest held-out branch score; ties use expert ID, never held-out routes.
    held = np.zeros_like(recalls)
    for b in range(len(y)):
        train = y.sum(0) - y[b]
        ranking = np.argsort(-train, axis=-1, kind='stable')
        for j, m in enumerate(budgets):
            held[:, j] += np.take_along_axis(y[b], ranking[:, :min(m*k, q.shape[-1])], -1).sum(-1)/k/len(y)
    return q, within, recalls, held


# from 结果/10-逐步预测上限/analyze.py (inner loop of extract)
def fork_targets(branch_topk, lengths, current_ids, experts, k):
    """Sufficient statistics of one fork state for every target in TARGETS.

    branch_topk: list of K arrays [n_b, L, k], the routed top-k of each branch
    at continuation steps 1..n_b. lengths: the K branch lengths. current_ids:
    [L, k] deterministic native selection at the fork token itself (N = 0, see
    moerp.router.native_topk).

    Returns a dict target -> (counts, within, recall, lobo) for every target
    whose required length is reached by all branches; counts are q times the
    denominator (8 for single steps, 512 for the 64-step window mean) as uint16.
    """
    L = current_ids.shape[0]
    cur = dense(current_ids, experts)
    out = {}
    for N in TARGETS:
        required = 64 if N == 'window64' else N
        if min(lengths) < required:
            continue
        if N == 0:
            y = np.broadcast_to(cur, (len(branch_topk), L, experts))
        elif N == 'window64':
            y = np.stack([dense(x, experts).mean(0) for x in branch_topk])
        else:
            y = dense(np.stack([x[N-1] for x in branch_topk]), experts)
        q, sw, rec, held = branch_stats(y, k)
        denominator = 512 if N == 'window64' else 8
        out[N] = (np.rint(q*denominator).astype(np.uint16), sw, rec, held)
    return out


# from 结果/10-逐步预测上限/analyze.py
def summarize(q, within, recall, lobo, pid, P, weights, repeats=K_BRANCHES):
    """Unclipped A2 ANOVA. Weights resample prompts with all their fork points.

    q [M, L, E], within [M, L], recall and lobo [M, L, 4], pid [M] prompt index
    in 0..P-1, weights [draws+1, P] (row 0 is the point estimate).
    Returns sigma_b2, sigma_w2 [draws+1, L], recall, lobo [draws+1, L, 4] and
    the weighted state count [draws+1].
    """
    M, L, E = q.shape
    assert M > 1
    n = np.bincount(pid, minlength=P).astype(float)
    Q = np.zeros((P, L, E), np.float64)
    V = np.zeros((P, L), np.float64)
    W = np.zeros_like(V)
    R = np.zeros((P, L, 4), np.float64)
    C = np.zeros_like(R)
    np.add.at(Q, pid, q)
    np.add.at(V, pid, np.square(q).sum(-1))
    np.add.at(W, pid, within)
    np.add.at(R, pid, recall)
    np.add.at(C, pid, lobo)
    count = weights @ n
    mean = (weights @ Q.reshape(P, -1)).reshape(-1, L, E)/count[:, None, None]
    varq = (weights @ V - count[:, None]*np.square(mean).sum(-1))/(count[:, None]-1)
    sw = (weights @ W)/count[:, None]
    sb = varq - sw/repeats
    rec = (weights @ R.reshape(P, -1)).reshape(-1, L, 4)/count[:, None, None]
    held = (weights @ C.reshape(P, -1)).reshape(-1, L, 4)/count[:, None, None]
    return sb, sw, rec, held, count


# from 结果/10-逐步预测上限/analyze.py
def bootstrap_weights(P, B, seed=SEED):
    """Prompt-cluster multiplicities [B+1, P]; row 0 is all ones (point estimate)."""
    rng = np.random.default_rng(seed)
    out = np.empty((B+1, P), np.float64)
    out[0] = 1
    for b in range(B):
        out[b+1] = np.bincount(rng.integers(P, size=P), minlength=P)
    return out


# from 结果/10-逐步预测上限/analyze.py
def interval(x):
    """Percentile 95% interval over bootstrap rows 1..B (row 0 is the point)."""
    return tuple(map(float, np.quantile(x[1:], [.025, .975])))


# from 结果/10-逐步预测上限/analyze.py
def layer_groups(layers):
    """Per layer, early/middle/late thirds and all layers, as (name, indices)."""
    groups = [(str(l), [j]) for j, l in enumerate(layers)]
    groups += [(s, a.tolist()) for s, a in zip(('early', 'middle', 'late'),
                                                np.array_split(np.arange(len(layers)), 3))]
    groups += [('all', list(range(len(layers))))]
    return groups


# from 结果/10-逐步预测上限/analyze.py
def aggregate_rows(model, cohort, N, sb, sw, rec, held, counts, layers, ids, boot=True):
    """rho rows and Recall* rows for every layer group. rho = sum B / sum (B + W)."""
    rows, rr = [], []
    for segment, indices in layer_groups(layers):
        b, w = sb[:, indices].sum(-1), sw[:, indices].sum(-1)
        rho = b/(b+w)
        lo, hi = interval(rho) if boot else ('', '')
        rows.append(dict(model=model, cohort=cohort, N=N, layer=segment, states=int(counts[0]),
                         prompts=len(set(ids)), sigma_b2=float(b[0]), sigma_w2=float(w[0]),
                         naive_mean_variance=float(b[0]+w[0]/8), rho=float(rho[0]),
                         ci_low=lo, ci_high=hi))
        for j, m in enumerate(BUDGETS):
            r, c = rec[:, indices, j].mean(-1), held[:, indices, j].mean(-1)
            rl, rh = interval(r) if boot else ('', '')
            cl, ch = interval(c) if boot else ('', '')
            rr.append(dict(model=model, cohort=cohort, N=N, layer=segment, budget_over_k=m,
                           recall_star_plugin=float(r[0]), ci_low=rl, ci_high=rh,
                           recall_lobo=float(c[0]), lobo_ci_low=cl, lobo_ci_high=ch,
                           plugin_minus_lobo=float(r[0]-c[0]), states=int(counts[0]),
                           prompts=len(set(ids))))
    return rows, rr


# from 结果/10-逐步预测上限/analyze.py
def profile_fit(curves, horizons, upper=1.):
    """Unweighted LS, I = a + b*exp(-h/tau), 0 <= a <= a+b <= upper.

    Profile a, b analytically on a preregistered log tau grid (1024 points
    from 0.05 to 4096). Handles all three triangle edges, not just clipping a
    free least-squares solution. upper=None drops the a+b bound (used for the
    mutual-information curves). curves is [draws, len(horizons)].
    """
    tau = np.geomspace(.05, 4096., 1024)
    x = np.exp(-np.asarray(horizons)[None, :]/tau[:, None])
    n = len(horizons)
    sx, sxx = x.sum(-1), np.square(x).sum(-1)
    sy = curves.sum(-1)[:, None]
    syy = np.square(curves).sum(-1)[:, None]
    sxy = curves @ x.T
    det = n*sxx - sx*sx
    a = (sy*sxx - sxy*sx)/det
    b = (n*sxy - sx*sy)/det

    def loss(a, b):
        return syy - 2*a*sy - 2*b*sxy + n*a*a + 2*a*b*sx + b*b*sxx

    err = np.where((a >= 0) & (b >= 0) & ((a+b <= upper) if upper is not None else True), loss(a, b), np.inf)
    bound = np.inf if upper is None else upper
    candidates = [
        (np.zeros_like(sxy), np.clip(sxy/sxx, 0, bound)),
        (np.broadcast_to(np.clip(sy/n, 0, bound), sxy.shape), np.zeros_like(sxy)),
    ]
    # Edge I0 = upper: y = x + a*(1 - x).
    if upper is not None:
        edge = np.clip((sy - sxy - upper*sx + upper*sxx)/(n - 2*sx + sxx), 0, upper)
        candidates.append((edge, upper-edge))
    for ca, cb in candidates:
        ce = loss(ca, cb)
        better = ce < err
        a, b, err = np.where(better, ca, a), np.where(better, cb, b), np.minimum(err, ce)
    best = err.argmin(-1)
    row = np.arange(len(curves))
    return dict(tau=tau[best], I_inf=a[row, best], I0=(a+b)[row, best],
                rmse=np.sqrt(np.maximum(0, err[row, best])/n),
                at_boundary=(best == 0) | (best == len(tau)-1))


# from 结果/10-逐步预测上限/analyze.py
def entropy(p):
    """Elementwise Bernoulli entropy, nats. Exact zero at both endpoints."""
    return -xlogy(p, p) - xlogy(1-p, 1-p)


# from 结果/10-逐步预测上限/analyze.py
def information_stats(q, pid, P, weights, K=K_BRANCHES):
    """Additive marginal MI, not joint-set MI. First-order conditional-entropy jackknife.

    I = sum_e H(mean_s q_se) - mean_s sum_e H(q_se).
    H_JK(q) = K H(q) - (K-1) mean_b H(q_{-b}); the mean over leave-one
    probabilities is computable from each expert's binary branch count c.
    The jackknife is a bias diagnostic/correction, not an unbiased small-K MI.
    Returns plug-in I, jackknife I, marginal entropy (all [draws+1, L]) and
    the weighted state count.
    """
    M, L, E = q.shape
    Q = np.zeros((P, L, E))
    Hp = np.zeros((P, L))
    Hj = np.zeros_like(Hp)
    counts = np.bincount(pid, minlength=P)
    np.add.at(Q, pid, q)
    h = entropy(q).sum(-1)
    c = q*K
    leave = (q*entropy(np.clip((c-1)/(K-1), 0, 1)) + (1-q)*entropy(np.clip(c/(K-1), 0, 1))).sum(-1)
    np.add.at(Hp, pid, h)
    np.add.at(Hj, pid, K*h - (K-1)*leave)
    n = weights @ counts
    mean = (weights @ Q.reshape(P, -1)).reshape(-1, L, E)/n[:, None, None]
    hg = entropy(np.clip(mean, 0, 1)).sum(-1)
    return hg - (weights @ Hp)/n[:, None], hg - (weights @ Hj)/n[:, None], hg, n


def _cohort_mask(valid, ni, cohort):
    mask = valid[:, ni].copy()
    if cohort == 'complete64':
        mask &= valid[:, HORIZONS.index(64)]
    return mask


# from 结果/10-逐步预测上限/analyze.py (analyze, without file I/O)
def rho_tables(d, layers, model, B=1000):
    """rho, Recall* and rho-proxy memory rows from the per-fork statistics cache.

    d holds the arrays written by extraction: counts [M, T, L, E] (uint16),
    within, recall, lobo, valid [M, T], pid [M], t [M] (fork position) and
    prompts. Cohorts: horizon_complete (all states valid at N), complete64
    (also valid at N=64), and t16/t64/t256 fork-depth diagnostics without CIs.
    Returns (rho_rows, recall_rows, memory_rows, bootstrap_curves).
    """
    P = len(d['prompts'])
    weights = bootstrap_weights(P, B)
    allrows, recalls, fits = [], [], []
    bootcurves = {}
    for cohort in ('horizon_complete', 'complete64'):
        curves = []
        for ni, N in enumerate(TARGETS):
            mask = _cohort_mask(d['valid'], ni, cohort)
            q = d['counts'][mask, ni].astype(float)/(512 if N == 'window64' else 8)
            sb, sw, r, c, n = summarize(q, d['within'][mask, ni], d['recall'][mask, ni],
                                        d['lobo'][mask, ni], d['pid'][mask], P, weights)
            rows, rr = aggregate_rows(model, cohort, N, sb, sw, r, c, n, layers, d['pid'][mask])
            allrows += rows
            recalls += rr
            if N != 'window64':
                # All bootstrap curves: layers + segments + trace aggregate.
                groups = [ix for _, ix in layer_groups(layers)]
                curves.append(np.stack([sb[:, g].sum(-1)/(sb[:, g].sum(-1)+sw[:, g].sum(-1)) for g in groups], -1))
        bootcurves[cohort] = np.stack(curves, -1)
        if cohort == 'complete64':
            names = [name for name, _ in layer_groups(layers)]
            for offset, variant in ((0, 'including_N0'), (1, 'positive_N_only')):
                for j, name in enumerate(names):
                    f = profile_fit(bootcurves[cohort][:, j, offset:], HORIZONS[offset:])
                    lo, hi = interval(f['tau'])
                    fits.append(dict(model=model, cohort=cohort, layer=name, fit=variant,
                                     I_definition='rho: Brier explained-variance proxy, not Shannon mutual information',
                                     I0=float(f['I0'][0]), I_inf=float(f['I_inf'][0]),
                                     lambda_per_step=float(1/f['tau'][0]), memory_steps=float(f['tau'][0]),
                                     ci_low=lo, ci_high=hi, rmse=float(f['rmse'][0]),
                                     grid_boundary=bool(f['at_boundary'][0]),
                                     bootstrap_boundary_fraction=float(f['at_boundary'][1:].mean())))
    # Fork depth diagnostics without CIs.
    for t in (16, 64, 256):
        for ni, N in enumerate(HORIZONS):
            mask = d['valid'][:, ni] & (d['t'] == t)
            q = d['counts'][mask, ni].astype(float)/8
            sb, sw, r, c, n = summarize(q, d['within'][mask, ni], d['recall'][mask, ni],
                                        d['lobo'][mask, ni], d['pid'][mask], P, weights[:1])
            rows, rr = aggregate_rows(model, 't'+str(t), N, sb, sw, r, c, n, layers, d['pid'][mask], False)
            allrows += rows
            recalls += rr
    return allrows, recalls, fits, bootcurves


# from 结果/10-逐步预测上限/analyze.py (information_analysis, without file I/O)
def information_tables(d, layers, model, B=1000):
    """Marginal MI I(N) rows and the routing-memory fits tau.

    The blog's routing memory is the complete64 cohort, fit 'including_N0',
    estimator 'jackknife', layer 'all'. Returns (rows, fits, bootstrap_curves).
    """
    P = len(d['prompts'])
    weights = bootstrap_weights(P, B)
    groups = layer_groups(layers)
    rows, fits, boots = [], [], {}
    for cohort in ('horizon_complete', 'complete64'):
        curves = {'plugin': [], 'jackknife': []}
        for ni, N in enumerate(HORIZONS):
            mask = _cohort_mask(d['valid'], ni, cohort)
            q = d['counts'][mask, ni].astype(float)/8
            ip, ij, hg, n = information_stats(q, d['pid'][mask], P, weights)
            gp, gj = [], []
            for name, ix in groups:
                v, j, h = ip[:, ix].mean(-1), ij[:, ix].mean(-1), hg[:, ix].mean(-1)
                lo, hi = interval(v)
                jl, jh = interval(j)
                rows.append(dict(model=model, cohort=cohort, N=N, layer=name, I_plugin_nats=float(v[0]),
                                 ci_low=lo, ci_high=hi, I_jackknife_nats=float(j[0]),
                                 jackknife_ci_low=jl, jackknife_ci_high=jh,
                                 marginal_entropy_nats=float(h[0]), states=int(n[0]),
                                 prompts=len(set(d['pid'][mask]))))
                gp.append(v)
                gj.append(j)
            curves['plugin'].append(np.stack(gp, -1))
            curves['jackknife'].append(np.stack(gj, -1))
        for estimator, values in curves.items():
            curves[estimator] = np.stack(values, -1)
            boots[cohort+'_'+estimator] = curves[estimator]
        if cohort == 'complete64':
            for estimator in ('plugin', 'jackknife'):
                for offset, variant in ((0, 'including_N0'), (1, 'positive_N_only')):
                    for j, (name, _) in enumerate(groups):
                        f = profile_fit(curves[estimator][:, j, offset:], HORIZONS[offset:], upper=None)
                        lo, hi = interval(f['tau'])
                        fits.append(dict(model=model, cohort=cohort, layer=name, fit=variant, estimator=estimator,
                                         I_definition='sum_e I(binary expert selection; fork prefix), nats, mean over layers; not joint-set MI',
                                         I0=float(f['I0'][0]), I_inf=float(f['I_inf'][0]),
                                         lambda_per_step=float(1/f['tau'][0]), memory_steps=float(f['tau'][0]),
                                         ci_low=lo, ci_high=hi, rmse=float(f['rmse'][0]),
                                         grid_boundary=bool(f['at_boundary'][0]),
                                         bootstrap_boundary_fraction=float(f['at_boundary'][1:].mean())))
    return rows, fits, boots


# from 结果/10-逐步预测上限/analyze.py (request_baseline, statistics part)
def request_rho(y, B=1000, model='', layers=(), target=''):
    """Request-level rho from R repeated free generations of each prompt.

    y is [P, R, L, E] (one prompt per row, R = 4 in the source). Uses the same
    ANOVA with repeats=R and one prompt per state. Returns rho rows.
    """
    P, R = y.shape[:2]
    weights = bootstrap_weights(P, B)
    q = y.mean(1)
    sw = y.var(1, ddof=1).sum(-1)
    dummy = np.zeros((*q.shape[:2], 4))
    sb, sw, r, c, n = summarize(q, sw, dummy, dummy, np.arange(P), P, weights, repeats=R)
    rows, _ = aggregate_rows(model, 'original_request', target, sb, sw, r, c, n, list(layers), np.arange(P))
    for row in rows:
        row['naive_mean_variance'] = row['sigma_b2'] + row['sigma_w2']/R
    return rows


# ---------------------------------------------------------------------------
# Per-state estimators for the newer models (experiment 14)
# ---------------------------------------------------------------------------

NS = HORIZONS


# from 代码/e14_statistics.py
def dense_checked(ids, E):
    """Like dense(), but asserts every ID is in range."""
    assert np.all((ids >= 0) & (ids < E))
    y = np.zeros((*ids.shape[:-1], E), np.float64)
    np.put_along_axis(y, ids.astype(np.int64), 1, axis=-1)
    return y


# from 代码/e14_statistics.py
def state_bootstrap_weights(prompt_ids, draws=1000, seed=SEED):
    """Multinomial prompt resampling expanded to states: [draws+1, states]."""
    ids = np.asarray(prompt_ids)
    unique, inverse = np.unique(ids, return_inverse=True)
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(len(unique), np.full(len(unique), 1/len(unique)), size=draws)
    return np.vstack((np.ones(len(ids)), counts[:, inverse])).astype(np.float64)


# from 代码/e14_statistics.py
def state_components(q, within, weights):
    """Finite eight-branch ANOVA. q [S, E]; within [S] is the trace of the
    unbiased branch covariance. Returns B = Var(q) - W/8 and W per draw."""
    q = np.asarray(q, np.float64)
    within = np.asarray(within, np.float64)
    w = np.asarray(weights, np.float64)
    n = w.sum(-1)
    mean = (w @ q)/n[:, None]
    W = w @ within/n
    V = (w @ np.square(q).sum(-1)/n - np.square(mean).sum(-1))*n/np.maximum(n-1, 1)
    B = V - W/8
    B[n <= 1] = np.nan
    W[n <= 1] = np.nan
    return B, W


# from 代码/e14_statistics.py
def state_scores(q, within, pred, weights):
    """A2 noise-corrected scores of a predictor against the branch means.

    D = mean ||pred - q||^2 - W/8. Key names follow the source:
    'capture' = (B - D)/B is the blog's captured share kappa, and
    'kappa' = (B - D)/(B + W) is the explained share R^2 = rho * kappa.
    """
    B, W = state_components(q, within, weights)
    n = weights.sum(-1)
    D = weights @ (np.square(np.asarray(pred) - q).sum(-1) - within/8)/n
    with np.errstate(divide='ignore', invalid='ignore'):
        return dict(B=B, W=W, D=D, rho=B/(B+W), kappa=(B-D)/(B+W), capture=(B-D)/B,
                    brier=(D+W)/q.shape[-1])


# from 代码/e14_statistics.py
def entropy_clipped(p):
    """Bernoulli entropy in nats with clipping instead of xlogy."""
    p = np.clip(np.asarray(p, np.float64), 0, 1)
    return -(p*np.log(np.maximum(p, 1e-300)) + (1-p)*np.log(np.maximum(1-p, 1e-300)))


# from 代码/e14_statistics.py
def state_information(q, weights, jackknife=True):
    """Additive marginal MI per draw; optional first-order jackknife (K = 8)."""
    n = weights.sum(-1)
    marginal = entropy_clipped(weights @ q/n[:, None]).sum(-1)
    h = entropy_clipped(q)
    if jackknife:
        # Each expert has m successes among eight branches. Remove one success or
        # failure with probabilities m/8 and 1-m/8; no branch resampling is assumed.
        m = 8*q
        loo = q*entropy_clipped((m-1)/7) + (1-q)*entropy_clipped(m/7)
        h = 8*h - 7*loo
    return marginal - weights @ h.sum(-1)/n


# from 代码/e14_statistics.py
def topk_recall(pred, target, k, multipliers=BUDGETS):
    """Mass of target among the top m*k experts of pred, over k, per multiplier."""
    order = np.argsort(-pred, axis=-1, kind='stable')
    return np.stack([np.take_along_axis(target, order[:, :min(m*k, target.shape[-1])], axis=-1).sum(-1)/k
                     for m in multipliers], -1)


# from 代码/e14_statistics.py
def oracle_recall(ybranches, k):
    """Plug-in Recall* and leave-one-branch-out recall from K = 8 branches."""
    q = ybranches.mean(0)
    plugin = topk_recall(q, q, k)
    loo = []
    for b in range(8):
        loo.append(topk_recall((8*q - ybranches[b])/7, ybranches[b], k))
    return plugin, np.mean(loo, axis=0)


# from 代码/e14_statistics.py
def memory_fit(curves, horizons=NS, positive_only=False):
    """Exponential memory fit on a 1024-point log tau grid (0.05 to 4096).

    Default: initial height fixed at the N = 0 value and plateau in [0, y0].
    positive_only: N > 0 points only, nonnegative plateau and amplitude.
    Returns [curves, 4]: tau, plateau, initial, rmse (NaN rows for invalid curves).
    """
    curves = np.atleast_2d(np.asarray(curves, np.float64))
    h = np.asarray(horizons, np.float64)
    grid = np.geomspace(.05, 4096, 1024)
    use = h > 0 if positive_only else np.ones(len(h), bool)
    results = []
    for y in curves:
        if not np.isfinite(y).all() or y[0] <= 0:
            results.append((np.nan, np.nan, np.nan, np.nan))
            continue
        ex = np.exp(-h[use][None]/grid[:, None])
        a = 1 - ex
        if not positive_only:
            plateau = np.clip((a*(y[use][None] - y[0]*ex)).sum(-1)/np.maximum(np.square(a).sum(-1), 1e-300), 0, y[0])
            initial = np.full(len(grid), y[0])
            fitted = initial[:, None]*ex + plateau[:, None]*a
        else:
            # Nonnegative plateau and amplitude, unconstrained initial height; solve the
            # two-column problem at each tau, including both nonnegative boundary fits.
            n = use.sum()
            s1 = ex.sum(-1)
            s2 = np.square(ex).sum(-1)
            sy = y[use].sum()
            sey = ex @ y[use]
            det = n*s2 - s1*s1
            amplitude = (n*sey - s1*sy)/np.maximum(det, 1e-300)
            plateau0 = (sy - amplitude*s1)/n
            aa = np.stack((plateau0, np.full(len(grid), max(sy/n, 0)), np.zeros(len(grid))))
            bb = np.stack((amplitude, np.zeros(len(grid)), np.maximum(sey/s2, 0)))
            rss = (np.square(y[use]).sum() - 2*aa*sy - 2*bb*sey + n*aa*aa + 2*aa*bb*s1 + bb*bb*s2)
            rss[0, (plateau0 < 0) | (amplitude < 0) | (det < 1e-20)] = np.inf
            take = rss.argmin(0)
            plateau = aa[take, np.arange(len(grid))]
            amp = bb[take, np.arange(len(grid))]
            initial = plateau + amp
            fitted = plateau[:, None] + (initial - plateau)[:, None]*ex
        mse = np.square(fitted - y[use][None]).mean(-1)
        best = int(np.argmin(mse))
        results.append((grid[best], plateau[best], initial[best], np.sqrt(mse[best])))
    return np.asarray(results)


# from 代码/e14_statistics.py
def summary(values):
    """Point (row 0) and percentile 95% interval over finite bootstrap rows."""
    values = np.asarray(values, np.float64)
    finite = values[1:][np.isfinite(values[1:])]
    return dict(point=float(values[0]) if np.isfinite(values[0]) else None,
                low=float(np.quantile(finite, .025)) if len(finite) else None,
                high=float(np.quantile(finite, .975)) if len(finite) else None,
                finite_bootstraps=len(finite))
