"""Batch composition: busiest-rank load under expert parallelism and its B^-1/2 law.

Setting. Recorded per-request expert demand actual [n, L, E] (tokens each
request sends to each expert over a window of W decode steps) is replayed on
8 ranks. Experts are placed per layer by an equal-capacity LPT placement
fitted to the TRAIN mean demand (an EPLB-style static placement), m = E/8
experts per rank. Two batches of B requests are drawn per repetition.

Busiest-rank excess = busiest rank load / mean rank load - 1. With random
batching the random part of each rank's load grows like sqrt(B) while the mean
grows like B, so the excess falls as B^-1/2; fit_slopes() estimates the
log-log slope with a replicate bootstrap.

Composed batching assigns requests to the two batches with a greedy pass and
pairwise swaps that minimize a predicted top-m (or max) load objective.
"""
import numpy as np

SEED = 20261105
BATCHES = (8, 16, 32, 64, 128)
M_VALUES = (1, 2, 4, 8, 16, 32)
RANKS = 8


# from 结果/05-模拟组合/sim_topm.py (prepare, placement part)
def lpt_placement(avg, ranks=RANKS):
    """Equal-capacity longest-processing-time placement per layer.

    avg [L, E] train mean demand. Returns placement [L, ranks, E/ranks] expert IDs.
    """
    L, E = avg.shape
    m = E//ranks
    placement = np.empty((L, ranks, m), int)
    for layer in range(L):
        sums = np.zeros(ranks)
        cnt = np.zeros(ranks, int)
        buckets = [[] for _ in range(ranks)]
        for e in np.argsort(-avg[layer]):
            eligible = np.where(cnt < m)[0]
            rank = eligible[np.argmin(sums[eligible])]
            buckets[rank].append(e)
            cnt[rank] += 1
            sums[rank] += avg[layer, e]
        placement[layer] = np.array(buckets)
    return placement


# from 结果/05-模拟组合/sim_topm.py (run) and 结果/05-模拟组合/sim_scaling_union.py (run)
def antithetic_draws(L, E, seed=SEED+991):
    """Sixteen antithetic standard-normal draws [16, L, E] for the 'mc' objective."""
    draws = np.random.default_rng(seed).standard_normal((8, L, E))
    return np.concatenate([draws, -draws], axis=0)


# from 结果/05-模拟组合/sim_topm.py (run)
def random_pair(rng, n, B, samples=4):
    """Two independent size-B batches (each without replacement) and the
    generation sample used for every request in this repetition."""
    groups = np.stack([rng.choice(n, B, False), rng.choice(n, B, False)])
    sample = rng.integers(samples, size=n)
    return groups, sample


# from 结果/05-模拟组合/sim_topm.py
def objective(mean, var, m, kind, draws):
    """Predicted top-m resource load relative to the mean, averaged over layers.

    kind 'z1645' / 'z2326' use mean + z*std; 'mc' averages over the
    antithetic normal draws.
    """
    std = np.sqrt(np.maximum(var, 0))
    scale = mean.mean(-1)
    if kind == 'mc':
        x = mean[None] + draws*std[None]
        top = np.partition(x, -m, axis=-1)[..., -m:].mean(axis=-1).mean(0)
    else:
        z = 1.645 if kind == 'z1645' else 2.326
        x = mean + z*std
        top = np.partition(x, -m, axis=-1)[..., -m:].mean(axis=-1)
    return np.divide(top, scale, out=np.zeros_like(top), where=scale > 0).mean()


# from 结果/05-模拟组合/sim_topm.py
def solve(ids, mean, var, pair, m, kind, draws, B, rng):
    """Split the 2B drawn requests into two batches of B by predicted top-m load.

    Requests drawn twice go to both batches; the rest are placed greedily in
    random order, then max(64, 2B) random pairwise swaps are tried.
    mean, var [n, L, E] predicted demand and its variance; pair [n, n] or None
    predicted pair interaction.
    """
    counts = np.bincount(ids, minlength=len(mean))
    groups = [[], []]
    dup = np.where(counts == 2)[0]
    rng.shuffle(dup)
    for k in dup:
        groups[0].append(k)
        groups[1].append(k)
    sums = np.stack([mean[g].sum(0) for g in groups])
    vs = np.stack([var[g].sum(0) for g in groups])

    def pairvar(pair_sum, mu):
        # Pair correction predicts a scalar per resource; distribute by batch mean.
        positive = np.maximum(mu, 0)
        total = positive.sum(-1, keepdims=True)
        weights = np.divide(positive, total, out=np.full_like(positive, 1/mu.shape[-1]), where=total > 0)
        return pair_sum*mu.shape[-1]*weights

    ps = np.zeros(2)
    if pair is not None:
        for b in (0, 1):
            ps[b] = np.triu(pair[np.ix_(groups[b], groups[b])], 1).sum()

    def score(s, v, p, count):
        return (count/B)*objective(s, v + (pairvar(p, s) if pair is not None else 0), m, kind, draws)

    singles = rng.permutation(np.where(counts == 1)[0])
    for k in singles:
        bs = [b for b in (0, 1) if len(groups[b]) < B]
        costs = []
        for b in bs:
            p = ps[b] + (pair[k, groups[b]].sum() if pair is not None else 0)
            costs.append(score(sums[b]+mean[k], vs[b]+var[k], p, len(groups[b])+1)
                         - score(sums[b], vs[b], ps[b], len(groups[b])))
        b = bs[int(np.argmin(costs))]
        if pair is not None:
            ps[b] += pair[k, groups[b]].sum()
        groups[b].append(k)
        sums[b] += mean[k]
        vs[b] += var[k]
    groups = np.array(groups, int)
    cur = sum(score(sums[b], vs[b], ps[b], B) for b in (0, 1))
    for a, b in rng.integers(B, size=(max(64, 2*B), 2)):
        x, y = groups[0, a], groups[1, b]
        if x == y or x in groups[1] or y in groups[0]:
            continue
        ns = sums + np.stack((mean[y]-mean[x], mean[x]-mean[y]))
        nv = vs + np.stack((var[y]-var[x], var[x]-var[y]))
        npair = ps.copy()
        if pair is not None:
            npair[0] += pair[y, groups[0]].sum() - pair[x, groups[0]].sum() - pair[y, x] + pair[x, x]
            npair[1] += pair[x, groups[1]].sum() - pair[y, groups[1]].sum() - pair[x, y] + pair[y, y]
        val = sum(score(ns[j], nv[j], npair[j], B) for j in (0, 1))
        if val < cur-1e-9:
            groups[0, a], groups[1, b] = y, x
            sums, vs, ps, cur = ns, nv, npair, val
    return groups


# from 代码/sim_batching_v2.py
def max_cost(mean, var, z):
    """Predicted max resource load mean + z*std, averaged over layers."""
    return np.max(mean + z*np.sqrt(np.maximum(var, 0)), axis=-1).mean()


# from 代码/sim_batching_v2.py
def partition(ids, mean, var, pair, z, B, rng):
    """Greedy plus pairwise-swap batch solver on the predicted max load.

    Duplicates are initially assigned to different batches; each prompt
    occurs once per batch.
    """
    groups = [[], []]
    sums = np.zeros((2, *mean.shape[1:]))
    vs = np.zeros_like(sums)
    counts = np.bincount(ids, minlength=len(mean))
    order = list(np.where(counts == 2)[0])
    rng.shuffle(order)
    for k in order:
        for b in (0, 1):
            groups[b].append(k)
            sums[b] += mean[k]
            vs[b] += var[k]
    singles = rng.permutation(np.where(counts == 1)[0])
    for k in singles:
        choices = [b for b in (0, 1) if len(groups[b]) < B]
        scores = []
        for b in choices:
            cov = pair[k, groups[b]].sum() if pair is not None and groups[b] else 0
            scores.append(max_cost(sums[b]+mean[k], vs[b]+var[k]+cov, z) - max_cost(sums[b], vs[b], z))
        b = choices[int(np.argmin(scores))]
        groups[b].append(k)
        sums[b] += mean[k]
        vs[b] += var[k]
    groups = np.array(groups, dtype=int)
    sums = mean[groups].sum(axis=1)
    vs = var[groups].sum(axis=1)
    if pair is not None:
        for b in (0, 1):
            vs[b] += np.triu(pair[np.ix_(groups[b], groups[b])], 1).sum()
    cur = sum(max_cost(sums[b], vs[b], z) for b in (0, 1))
    for a, b in rng.integers(B, size=(max(64, 2*B), 2)):
        x, y = groups[0, a], groups[1, b]
        if x == y or x in groups[1] or y in groups[0]:
            continue
        ns = sums + np.stack((mean[y]-mean[x], mean[x]-mean[y]))
        nv = vs + np.stack((var[y]-var[x], var[x]-var[y]))
        if pair is not None:
            nv[0] += pair[y, groups[0]].sum() - pair[x, groups[0]].sum() - pair[y, x] + pair[x, x]
            nv[1] += pair[x, groups[1]].sum() - pair[y, groups[1]].sum() - pair[x, y] + pair[y, y]
        new = max_cost(ns[0], nv[0], z) + max_cost(ns[1], nv[1], z)
        if new < cur-1e-9:
            groups[0, a], groups[1, b] = y, x
            sums, vs, cur = ns, nv, new
    return groups


# from 代码/sim_batching_v2.py
def measures(groups, actual):
    """Resource-load variance, mean max/mean ratio and all max/mean ratios."""
    x = actual[groups].sum(1)
    mu = x.mean(-1)
    v = ((x - mu[..., None])**2).sum(-1)
    ratio = x.max(-1)/mu
    return v.mean(), ratio.mean(), ratio.ravel()


# from 结果/05-模拟组合/sim_topm.py
def metrics(g, actual, avg, placement, m_values=M_VALUES):
    """Load metrics of a two-batch assignment g [2, B].

    Returns raw variance, residual variance (after removing the systematic
    B * centered mean), the cross term, top-m means {m: [2, L, 2] (raw,
    centered) relative to the mean} and the raw busiest-rank ratio rankmax
    [2, L] = busiest rank load / mean rank load.
    """
    load = actual[g].sum(1)
    mu = load.mean(-1, keepdims=True)
    center = avg - avg.mean(-1, keepdims=True)
    residual = load - mu - g.shape[1]*center
    corrected = load - g.shape[1]*center
    rawvar = ((load-mu)**2).sum(-1).mean()
    resvar = (residual**2).sum(-1).mean()
    cross = (2*g.shape[1]*residual*center).sum(-1).mean()
    sorted_raw = np.sort(load, axis=-1)[..., ::-1]
    sorted_adj = np.sort(corrected, axis=-1)[..., ::-1]
    means = {}
    E = load.shape[-1]
    for m in m_values:
        if m <= E//2:
            means[m] = np.stack((sorted_raw[..., :m].mean(-1)/mu[..., 0], sorted_adj[..., :m].mean(-1)/mu[..., 0]), -1)
    rankloads = np.take_along_axis(load[:, :, None, :], np.broadcast_to(placement[None], (len(g), *placement.shape)), axis=3).sum(-1)
    rankmax = rankloads.max(-1)/(mu[..., 0]*E/8)
    return rawvar, resvar, cross, means, rankmax


# from 结果/05-模拟组合/sim_scaling_union.py
def rank_masks(placement, E):
    """Per layer and rank, a uint64 bitmask of the experts placed on that rank."""
    L = placement.shape[0]
    out = np.zeros((L, 8, E//64), np.uint64)
    for l in range(L):
        for rank in range(8):
            for e in placement[l, rank]:
                out[l, rank, e//64] |= np.left_shift(np.uint64(1), np.uint64(e % 64))
    return out


# from 结果/05-模拟组合/sim_scaling_union.py (metrics)
def scaling_metrics(g, actual, avg, placement, m, truth=None, ranks=None):
    """Metrics used for the B sweep.

    'rankmax' is the busiest-rank ratio after removing the systematic
    B * centered train mean from each expert's load (the EPLB-corrected
    busiest rank); 'rankmax_raw' is the uncorrected ratio. Excess = ratio - 1.
    With per-step bit traces truth [n, W, L, E/64] and rank_masks(), the
    per-step expert union and per-card counts are added.
    """
    rawvar, resvar, cross, topms, rankmax = metrics(g, actual, avg, placement)
    B = g.shape[1]
    load = actual[g].sum(1)
    mu = load.mean(-1)
    center = avg - avg.mean(-1, keepdims=True)
    adjusted = load - B*center
    rankload = np.take_along_axis(adjusted[:, :, None, :],
                                  np.broadcast_to(placement[None], (2, *placement.shape)), axis=3).sum(-1)
    centered_rank = rankload.max(-1)/(mu*load.shape[-1]/8)
    out = dict(rawvar=rawvar, resvar=resvar, topm=topms[m][..., 1].mean(), rankmax=centered_rank.mean(),
               rankmax_raw=rankmax.mean())
    if truth is not None:
        bit = np.bitwise_or.reduce(truth[g], axis=1)
        union = np.bitwise_count(bit).sum(-1)
        rank = np.bitwise_count(np.bitwise_and(bit[:, :, :, None, :], ranks[None, None])).sum(-1)
        out.update(union=union.mean(), percard=rank.mean(), cardmax=rank.max(-1).mean(),
                   union_p99=np.quantile(union, .99), cardmax_p99=np.quantile(rank.max(-1), .99))
        out.update({f'card{c}': rank[..., c].mean() for c in range(8)})
    return out


# from 结果/05-模拟组合/sim_topm.py (summarize)
def variance_summary(samples, base, prefill, B, sysvar, rng):
    """Variance reductions vs random with a replicate-level bootstrap.

    samples, base, prefill: lists of metrics() tuples for the method, random
    and prefill batching. Replicate resampling preserves shared prompts,
    layers and pairings. Returns (row, bootstrap index matrix).
    """
    reps = len(samples)
    ix = rng.integers(reps, size=(1000, reps))
    av = np.array([s[0] for s in samples])
    bv = np.array([s[0] for s in base])
    ar = np.array([s[1] for s in samples])
    br = np.array([s[1] for s in base])
    pv = np.array([s[0] for s in prefill])
    pr = np.array([s[1] for s in prefill])
    row = {'var_raw': av.mean(), 'var_random': bv.mean(), 'systematic': sysvar,
           'cross_random': np.mean([s[2] for s in base]), 'var_residual_random': br.mean(),
           'var_reduction': 1-av.mean()/bv.mean(),
           'var_removable_reduction': (bv.mean()-av.mean())/(bv.mean()-sysvar),
           'var_centered_reduction': 1-ar.mean()/br.mean()}
    for name, arr in [('var_reduction', 1-av[ix].mean(1)/bv[ix].mean(1)),
                      ('var_removable_reduction', (bv[ix].mean(1)-av[ix].mean(1))/(bv[ix].mean(1)-sysvar)),
                      ('var_centered_reduction', 1-ar[ix].mean(1)/br[ix].mean(1))]:
        row[name+'_lo'], row[name+'_hi'] = np.quantile(arr, [.025, .975])
    for name, numerator, denom in [('var_reduction', pv-av, bv), ('var_removable_reduction', pv-av, bv-sysvar),
                                   ('var_centered_reduction', pr-ar, br)]:
        row[name+'_increment_b'] = numerator.mean()/denom.mean()
        delta = numerator[ix].mean(1)/denom[ix].mean(1)
        row[name+'_increment_lo'], row[name+'_increment_hi'] = np.quantile(delta, [.025, .975])
    return row, ix


# from 结果/05-模拟组合/sim_topm.py (stat)
def reduction_stat(a, b, prefill, ix):
    """Mean and p99 reduction of a per-replicate metric vs random, with CIs.

    The busiest-rank cut is reduction_stat over the rankmax arrays of
    metrics(): its 'mean_reduction' (reported as eplb_mean_reduction).
    """
    aa = np.stack(a)
    bb = np.stack(b)
    pp = np.stack(prefill)
    out = {}
    for name, f in [('mean', lambda x: x.mean(axis=tuple(range(1, x.ndim)))),
                    ('p99', lambda x: np.quantile(x.reshape(x.shape[0], -1), .99, axis=1))]:
        x = f(aa[None])[0]
        y = f(bb[None])[0]
        xb = f(aa[ix])
        yb = f(bb[ix])
        rr = 1-x/y
        rb = 1-xb/yb
        out[name] = x
        out[name+'_random'] = y
        out[name+'_reduction'] = rr
        out[name+'_lo'], out[name+'_hi'] = np.quantile(rb, [.025, .975])
        out[name+'_increment_b'] = (f(pp[None])[0]-x)/y
        delta = (f(pp[ix])-xb)/yb
        out[name+'_increment_lo'], out[name+'_increment_hi'] = np.quantile(delta, [.025, .975])
    return out


# from 结果/05-模拟组合/sim_scaling_union.py (summary)
def replicate_summary(samples, method, keys, rng):
    """Per-metric mean, random mean, reduction and replicate-bootstrap CI.

    samples: {method: [scaling_metrics() dicts]} including 'random'.
    """
    a = samples[method]
    base = samples['random']
    n = len(a)
    ix = rng.integers(n, size=(1000, n))
    row = dict(method=method, repetitions=n)
    for k in keys:
        x = np.array([v[k] for v in a])
        y = np.array([v[k] for v in base])
        xb = x[ix].mean(1)
        yb = y[ix].mean(1)
        row[k] = x.mean()
        row[k+'_random'] = y.mean()
        row[k+'_reduction'] = 1-x.mean()/y.mean()
        row[k+'_lo'], row[k+'_hi'] = np.quantile(1-xb/yb, [.025, .975])
    return row


# from 结果/05-模拟组合/sim_scaling_union.py (fit_slopes)
def fit_slopes(samples, reps, batches=BATCHES, methods=('prefill', 'oracle_mean', 'oracle_actual'),
               metrics_=('topm_random_excess', 'rankmax_random_excess', 'topm_gain', 'rankmax_gain', 'resvar_fraction'),
               seed=SEED+77):
    """OLS slope of log(metric) on log(B) with a 1000-draw replicate bootstrap.

    samples: {B: {method: [scaling_metrics() dicts]}} with 'random' present.
    '<key>_random_excess' = mean over random replicates of (key - 1) (the
    blog's busiest-rank excess uses key 'rankmax'); '<key>_gain' = random minus
    method; 'resvar_fraction' = 1 - method/random residual variance. Bootstrap
    draws with any nonpositive value are dropped (count reported).
    """
    x = np.log(np.array(batches, dtype=float))
    xc = x - x.mean()
    rng = np.random.default_rng(seed)
    out = []
    for method in methods:
        for metric in metrics_:
            vals, boot = [], []
            for B in batches:
                s = samples[B]
                rnd = np.array([r for r in s['random']])
                sel = np.array([r for r in s[method]])
                if metric.endswith('_random_excess'):
                    key = metric.split('_')[0]
                    z = np.array([a[key]-1 for a in rnd])
                    vals.append(z.mean())
                    ii = rng.integers(reps, size=(1000, reps))
                    boot.append(z[ii].mean(1))
                elif metric.endswith('_gain'):
                    key = metric.split('_')[0]
                    z = np.array([a[key]-b[key] for a, b in zip(rnd, sel)])
                    vals.append(z.mean())
                    ii = rng.integers(reps, size=(1000, reps))
                    boot.append(z[ii].mean(1))
                else:
                    a = np.array([z['resvar'] for z in rnd])
                    b = np.array([z['resvar'] for z in sel])
                    vals.append(1-b.mean()/a.mean())
                    ii = rng.integers(reps, size=(1000, reps))
                    boot.append(1-b[ii].mean(1)/a[ii].mean(1))
            vals = np.array(vals)
            boot = np.array(boot).T
            good = np.all(boot > 0, axis=1)
            slopes = np.log(boot[good]) @ xc/(xc @ xc)
            slope = np.log(vals) @ xc/(xc @ xc) if np.all(vals > 0) else np.nan
            lo, hi = np.quantile(slopes, [.025, .975]) if len(slopes) else (np.nan, np.nan)
            out.append(dict(method=method, metric=metric, slope=slope, ci_low=lo, ci_high=hi,
                            bootstrap_valid=len(slopes), bootstrap_total=1000, repetitions=reps,
                            values=';'.join(map(str, vals))))
    return out
