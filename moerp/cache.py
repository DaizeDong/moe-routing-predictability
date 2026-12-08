"""Per-layer expert-cache replay on real batched routing traces.

Each MoE layer has its own C expert slots (C = c * k for cache_over_k = c).
A batched decode step references the union of experts its live requests
route to; every missing expert must be loaded (mandatory admission), and when
the layer is full a victim is evicted. Policies:

  LRU, LFU (cumulative count, LRU tie break), Belady/MIN (exact next use,
  offline bound), pure forecast ranking, a convex hybrid of LFU frequency and
  forecast scores (mixing weight lambda), Predictive Marker, a byte guard and
  the LRU time guard.

The time guard follows the hybrid until the causal running prefix of
(compute + misses * load + paid predictor cost) first exceeds 1.05 times the
same prefix for LRU, then switches that batch group to LRU for good. That
bounds every group by 1.05 * LRU time + the crossing overshoot + one refill of
L * C expert copies.

Forecast scores are refreshed every m steps (refresh period) and only heads
that are paid for may influence the ranking.

Traces: actual [S, L, A] uint8 expert IDs referenced at batch step s and layer
j, sorted by descending request count (stable), with sizes [S, L] valid entries;
counts [S, L, E] requests per expert; offsets [G+1] batch-group boundaries.
"""
import numpy as np
from numba import njit

from .cost_model import PROFILES, model_dims, expert_bytes, step_compute_ms

NS = (1, 2, 4, 16)                    # forecast heads (leads) of the step predictors
REFRESH = (1, 2, 4, 8, 16)            # refresh periods m searched on validation
WEIGHTS = (0., .1, .25, .5, .75, .9, 1.)   # hybrid mixing weights lambda
CAPACITIES = (1, 2, 4, 8)             # cache_over_k
GROUP_SEED = 20261108
STRESS_SEED = 20261121

# Replay modes for replay(): 0 LRU, 1 LFU, 2 pure forecast, 3 hybrid,
# 4 Predictive Marker, 5 byte guard, 6 random Marker.
LRU, LFU, FORECAST, HYBRID, PREDICTIVE_MARKER, BYTE_GUARD, RANDOM_MARKER = range(7)


# from 代码/prefetch12v3_engine.py
@njit(cache=True)
def next_references(actual, sizes, offsets, E):
    """Position code s*E + r of the next reference of the same expert (Belady)."""
    out = np.full(actual.shape, 2147483647, np.int32)
    for gi in range(len(offsets)-1):
        lo, hi = offsets[gi], offsets[gi+1]
        for j in range(actual.shape[1]):
            nxt = np.full(E, 2147483647, np.int64)
            for s in range(hi-1, lo-1, -1):
                for r in range(sizes[s, j]-1, -1, -1):
                    e = int(actual[s, j, r])
                    out[s, j, r] = nxt[e]
                    nxt[e] = s*E + r
    return out


# from 代码/prefetch12v3_engine.py
@njit(cache=True)
def paging(actual, sizes, counts, offsets, C, mode, ranks, nxt):
    """Mandatory-admission paging: mode 0 LRU, 1 cumulative LFU/LRU tie, 2 exact Belady, 3 forecast.

    Ranks increase with predicted retention value. Ties in the forecast retain
    recently used residents. No future true length or route enters mode 3.
    Oracle next use (nxt from next_references) includes remaining references of
    the current batch step. Returns per-step misses, hits and token hits.
    """
    S, L, _ = actual.shape
    E = counts.shape[-1]
    C = min(C, E)
    misses = np.zeros(S, np.int64)
    hits = np.zeros(S, np.int64)
    tokenhits = np.zeros(S, np.int64)
    for gi in range(len(offsets)-1):
        for j in range(L):
            resident = np.zeros(E, np.bool_)
            last = np.full(E, -1, np.int64)
            freq = np.zeros(E, np.int64)
            future = np.full(E, 2147483647, np.int64)
            used = 0
            for s in range(offsets[gi], offsets[gi+1]):
                for r in range(sizes[s, j]):
                    e = int(actual[s, j, r])
                    pos = s*E + r
                    if resident[e]:
                        hits[s] += 1
                        tokenhits[s] += int(counts[s, j, e])
                    else:
                        misses[s] += 1
                        if used == C:
                            victim = -1
                            for v in range(E):
                                if not resident[v]:
                                    continue
                                if victim < 0:
                                    victim = v
                                    continue
                                if mode == 0:
                                    better = last[v] < last[victim]
                                elif mode == 1:
                                    better = freq[v] < freq[victim] or (freq[v] == freq[victim] and last[v] < last[victim])
                                elif mode == 2:
                                    better = future[v] > future[victim] or (future[v] == future[victim] and v < victim)
                                else:
                                    better = ranks[s, j, v] < ranks[s, j, victim] or (ranks[s, j, v] == ranks[s, j, victim] and last[v] < last[victim])
                                if better:
                                    victim = v
                            assert victim >= 0
                            resident[victim] = False
                        else:
                            used += 1
                        resident[e] = True
                    last[e] = pos
                    freq[e] += 1
                    future[e] = nxt[s, j, r]
    return misses, hits, tokenhits


# from 代码/prefetch12v4_engine.py
@njit(cache=True)
def replay(actual, sizes, counts, offsets, C, mode, q, eta, weight, seed, cutovers):
    """CPU paging: 0 LRU; 1 LFU; 2 pure forecast; 3 hybrid; 4 Predictive Marker; 5 byte guard; 6 Marker.

    q [S, L, E] retention scores (higher keeps), eta [S, L, E] predicted next-use
    gaps for the Marker variants, weight the hybrid mixing weight lambda:
    hybrid score = (1 - lambda) * freq / accesses + lambda * q.
    cutovers[g] is the last predictive step in group g; -1 for no external
    cutover (after it the group runs LRU). Mode 5 follows the forecast until
    P > 1.05 L in misses, then permanently uses LRU in that layer/group; it
    satisfies P_final <= 1.05 L_final + C + 1. Marker predictions are stamped
    at access and remain unchanged until that page is referenced again
    (Algorithm 1 of Lykouris and Vassilvitskii, 2020).
    Returns misses, hits, token hits, predictor-call flags, switches, stats.
    """
    S, L, _ = actual.shape
    E = counts.shape[-1]
    C = min(C, E)
    misses = np.zeros(S, np.int64)
    hits = np.zeros(S, np.int64)
    tokenhits = np.zeros(S, np.int64)
    calls = np.zeros(S, np.bool_)
    switches = np.zeros(S, np.int64)
    stats = np.zeros(6, np.float64)
    harmonic = 0.
    for i in range(C):
        harmonic += 1./(i+1)
    for gi in range(len(offsets)-1):
        lo, hi = offsets[gi], offsets[gi+1]
        for j in range(L):
            np.random.seed((seed + 1009*j + 104729*gi) % 2147483647)
            slots = np.full(C, -1, np.int64)
            where = np.full(E, -1, np.int64)
            last = np.full(E, -1, np.int64)
            freq = np.zeros(E, np.int64)
            used = 0
            counter = 0
            marked = np.zeros(E, np.bool_)
            prior = np.zeros(E, np.bool_)
            owner = np.full(E, -1, np.int64)
            chain = np.zeros(C, np.int64)
            nchains = 0
            nmarked = 0
            deadline = np.zeros(E, np.float64)
            shadow = np.full(C, -1, np.int64)
            shadow_where = np.full(E, -1, np.int64)
            shadow_used = 0
            pm = 0
            lm = 0
            fallen = False
            for s in range(lo, hi):
                external = cutovers[gi] >= 0 and s > cutovers[gi]
                current = 0 if external or fallen else mode
                if s > lo and current in (2, 4, 5):
                    calls[s] = True
                if s > lo and current == 3 and weight > 0:
                    calls[s] = True
                for r in range(sizes[s, j]):
                    e = int(actual[s, j, r])
                    # Shared access-history timestamps update only after both
                    # real and shadow decisions, including nonresident pages.
                    if mode == 5:
                        if shadow_where[e] < 0:
                            lm += 1
                            if shadow_used < C:
                                si = shadow_used
                                shadow_used += 1
                            else:
                                si = 0
                                for z in range(1, C):
                                    if last[shadow[z]] < last[shadow[si]]:
                                        si = z
                                shadow_where[shadow[si]] = -1
                            shadow[si] = e
                            shadow_where[e] = si
                    if current in (4, 6):
                        deadline[e] = counter - r + sizes[s, j]*max(1., eta[s, j, e]) + (sizes[s, j]-1)/2.
                    if where[e] >= 0:
                        hits[s] += 1
                        tokenhits[s] += int(counts[s, j, e])
                    else:
                        misses[s] += 1
                        pm += 1
                        if used < C:
                            slot = used
                            used += 1
                        else:
                            slot = -1
                            newchain = -1
                            random_choice = False
                            if current in (4, 6):
                                if nmarked == C:
                                    for v in range(E):
                                        marked[v] = False
                                        prior[v] = where[v] >= 0
                                        owner[v] = -1
                                    nmarked = 0
                                    nchains = 0
                                    stats[0] += 1
                                if current == 6:
                                    random_choice = True
                                elif not prior[e]:
                                    newchain = nchains
                                    nchains += 1
                                    chain[newchain] = 1
                                else:
                                    newchain = owner[e]
                                    assert newchain >= 0
                                    chain[newchain] += 1
                                    random_choice = chain[newchain] > harmonic
                                if random_choice:
                                    number = 0
                                    for z in range(C):
                                        if not marked[slots[z]]:
                                            number += 1
                                    take = np.random.randint(number)
                                    for z in range(C):
                                        if not marked[slots[z]]:
                                            if take == 0:
                                                slot = z
                                                break
                                            take -= 1
                                    stats[1] += 1
                                else:
                                    for z in range(C):
                                        v = slots[z]
                                        if marked[v]:
                                            continue
                                        if slot < 0 or deadline[v] > deadline[slots[slot]] or (deadline[v] == deadline[slots[slot]] and last[v] < last[slots[slot]]):
                                            slot = z
                                    stats[2] += 1
                                if current == 4:
                                    owner[slots[slot]] = newchain
                            else:
                                for z in range(C):
                                    v = slots[z]
                                    if slot < 0:
                                        slot = z
                                        continue
                                    old = slots[slot]
                                    if current == 0:
                                        better = last[v] < last[old]
                                    elif current == 1 or (current == 3 and weight == 0):
                                        better = freq[v] < freq[old] or (freq[v] == freq[old] and last[v] < last[old])
                                    else:
                                        sv = q[s, j, v]
                                        so = q[s, j, old]
                                        if current == 3:
                                            sv = (1-weight)*freq[v]/max(1, counter) + weight*sv
                                            so = (1-weight)*freq[old]/max(1, counter) + weight*so
                                        better = sv < so or (sv == so and last[v] < last[old])
                                    if better:
                                        slot = z
                            assert slot >= 0
                            where[slots[slot]] = -1
                        slots[slot] = e
                        where[e] = slot
                    if current in (4, 6) and not marked[e]:
                        marked[e] = True
                        nmarked += 1
                    freq[e] += 1
                    last[e] = counter
                    counter += 1
                    if mode == 5 and not fallen and pm > 1.05*lm:
                        fallen = True
                        switches[s] += 1
                        stats[3] += 1
                        current = 0
            if mode == 5:
                assert pm <= 1.05*lm + C + 1 + 1e-8
                stats[4] += 1.05*lm + C + 1 - pm
                stats[5] += lm
    return misses, hits, tokenhits, calls, switches, stats


# from 代码/prefetch12v4_run.py
def first_cost_crossing(miss, lru, compute, pred, offsets, load_ms):
    """Earliest observed prefix crossing of 1.05 x LRU time; the counterfactual tail is never read.

    After the crossing step, LRU cache coupling costs at most L*C expert copies.
    Returns per-group cut step (-1 for none) and the overshoot at the cut.
    """
    cuts = np.full(len(offsets)-1, -1, np.int64)
    overshoot = np.zeros(len(cuts))
    for gi, (lo, hi) in enumerate(zip(offsets[:-1], offsets[1:])):
        debt = 0.
        for s in range(lo, hi):
            increment = (compute[s] + load_ms*miss[s] + pred[s]) - 1.05*(compute[s] + load_ms*lru[s])
            debt += increment
            if debt > 1e-9:
                cuts[gi] = s
                overshoot[gi] = max(0., increment)
                break
    return cuts, overshoot


# from 代码/prefetch12v4_run.py
def corrupt(q1, q16, eta, offsets, condition, seed):
    """Stress forecasts: 'noise' multiplies by lognormal(0, 1) per 64-step block, 'shuffle' permutes experts."""
    if condition == 'clean':
        return q1, q16, eta
    rng = np.random.default_rng(seed)
    a = np.empty_like(q1)
    b = np.empty_like(q16)
    c = np.empty_like(eta)
    if condition == 'noise':
        for lo in range(0, len(a), 64):
            hi = min(len(a), lo+64)
            z = np.exp(np.clip(rng.normal(0, 1, a[lo:hi].shape), -8, 8)).astype(np.float32)
            for out, x in ((a, q1), (b, q16)):
                value = x[lo:hi]*z
                out[lo:hi] = value/np.maximum(value.sum(-1, keepdims=True), 1e-12)
            c[lo:hi] = np.clip(eta[lo:hi]/z, 1, 1e6)
    else:
        assert condition == 'shuffle'
        for lo, hi in zip(offsets[:-1], offsets[1:]):
            for j in range(a.shape[1]):
                perm = rng.permutation(a.shape[-1])
                for out, x in ((a, q1), (b, q16), (c, eta)):
                    out[lo:hi, j] = x[lo:hi, j][:, perm]
    return a, b, c


# from 代码/prefetch12v2_run.py
def wquantile(value, weight, q):
    """Weighted quantile with integer weights (e.g. live requests per step)."""
    order = np.argsort(value, kind='stable')
    v = value[order]
    cum = np.cumsum(weight[order])
    rank = q*(int(cum[-1])-1)
    lo = int(np.floor(rank))
    hi = int(np.ceil(rank))
    if hi != lo:
        return float(v[np.searchsorted(cum, lo, side='right')]*(hi-rank)
                     + v[np.searchsorted(cum, hi, side='right')]*(rank-lo))
    return float(v[np.searchsorted(cum, lo, side='right')])


# from 代码/prefetch12v4b_prepare.py
def hazards(prob):
    """Marginals at the four heads and the independent any-use hazard over leads 1..16.

    prob [T, 4, L, E] activation probabilities for NS = (1, 2, 4, 16); missing
    leads are linearly interpolated. Returns [T, 5, L, E]: -log(1 - p) per head
    and, in slot 4, the summed hazard over leads 1..16.
    """
    p = np.clip(prob, 0., 1.-1e-6).astype(np.float32)
    out = np.empty((len(p), 5, *p.shape[2:]), np.float32)
    out[:, :4] = -np.log1p(-p)
    out[:, 4] = 0.
    for n in range(1, 17):
        hi = int(np.searchsorted(NS, n))
        lo = max(0, hi-1)
        marginal = p[:, hi] if NS[hi] == n else p[:, lo] + np.float32((n-NS[lo])/(NS[hi]-NS[lo]))*(p[:, hi]-p[:, lo])
        out[:, 4] -= np.log1p(-marginal)
    return out


# from 代码/prefetch12_amort_common.py
def aligned(prob, m, compute_eta=True):
    """At source s reuse the forecast paid at refresh r = floor(s/m)*m.

    N1 holds the previously paid N1 probability; it cannot consume unpaid heads.
    H16 uses all four paid marginals, shifted to n + s - r. Missing horizon
    marginals are interpolated, with constant N16 tail through N23, never
    future-source data. Returns ([T, 2, L, E] = (N1 hazard, H16 hazard), eta).
    """
    t = np.arange(len(prob))
    r = t//m*m
    age = t - r
    if not compute_eta:
        # Group equal forecast ages so each interpolation uses contiguous source
        # blocks and never duplicates all four marginals m times in memory.
        base = np.clip(prob[::m].astype(np.float32), 0., 1.-1e-6)
        out = np.zeros((len(prob), 2, *base.shape[2:]), np.float32)
        out[:, 0] = -np.log1p(-base[:, 0])[t//m]
        for d in range(min(m, len(prob))):
            indices = np.arange(d, len(prob), m)
            p = base[:len(indices)]
            value = np.zeros((len(indices), *base.shape[2:]), np.float32)
            for N in range(1, 17):
                n = min(d+N, 16)
                right = int(np.searchsorted(NS, n))
                left = max(0, right-1)
                fraction = np.float64((n-NS[left])/max(1, NS[right]-NS[left]))
                marginal = p[:, left].astype(np.float64) + fraction*(p[:, right]-p[:, left]).astype(np.float64)
                value += -np.log1p(-marginal)
            out[indices, 1] = value
        return out, None
    p = np.clip(prob[r].astype(np.float32), 0., 1.-1e-6)
    out = np.zeros((len(p), 2, *p.shape[2:]), np.float32)
    out[:, 0] = -np.log1p(-p[:, 0])
    survival = np.ones(p.shape[:1]+p.shape[2:], np.float64)
    expected = np.zeros_like(survival)

    def marginal(n):
        n = np.minimum(n, 16)
        right = np.searchsorted(NS, n)
        left = np.maximum(0, right-1)
        a = (n-np.asarray(NS)[left])/np.maximum(1, np.asarray(NS)[right]-np.asarray(NS)[left])
        return p[t, left] + a[:, None, None]*(p[t, right]-p[t, left])

    for n in range(1, 17):
        q = marginal(age+n)
        hz = -np.log1p(-q)
        out[:, 1] += hz
        if n >= 2:
            expected += survival
            survival *= np.exp(-hz.astype(np.float64))
    eta = np.clip(expected + survival/np.maximum(marginal(age+16), 1e-6), 1., 1e6)
    return out, eta


# from 代码/prefetch12_final_replay.py
def is_decision_line(line):
    """Decision-target heads (dtgt_*) predict the H16 window directly in their fourth output."""
    return line.startswith('dtgt_')


# from 代码/prefetch12_final_replay.py
def source_scores(p, m, line, head):
    """Retention scores at each source step from forecasts refreshed every m steps.

    p [T, 4, L, E]. N1 pays and uses only the N1 head. A decision window H16
    pays and uses only its N16 output, holding the stale window score between
    refreshes. A marginal H16 pays all four heads and uses the aged hazard.
    No uncharged head may influence the retention ranking.
    """
    anchor = np.arange(len(p))//m*m
    if head == 'N1':
        return -np.log1p(-np.clip(p[anchor, 0].astype(np.float32), 0., 1.-1e-6))
    if is_decision_line(line):
        return -np.log1p(-np.clip(p[anchor, 3].astype(np.float32), 0., 1.-1e-6))
    return hazards(p)[:, 4] if m == 1 else aligned(p, m, compute_eta=False)[0][:, 1]


# from 代码/prefetch12_final_replay.py (base, trace construction) and 代码/prefetch12v2_batches.py
def build_batch_trace(seqs, B, rep, E, L, k):
    """Deterministic random static batches and their union reference trace.

    seqs: list of dicts with 'route' [length, L, k] expert IDs and 'length'.
    Groups are consecutive slices of a permutation drawn with seed
    20261108 + 997*B + rep; finished requests leave the batch (no padding, no
    replenishment). Returns (meta, x) with x holding actual, asize, counts,
    active and offsets.
    """
    ids = np.random.default_rng(GROUP_SEED + B*997 + rep).permutation(len(seqs))
    groups = [ids[i:i+B].tolist() for i in range(0, len(ids), B)]
    offsets = np.r_[0, np.cumsum([max(seqs[i]['length'] for i in g) for g in groups])].astype(np.int64)
    S = int(offsets[-1])
    counts = np.zeros((S, L, E), np.uint8)
    active = np.zeros(S, np.int64)
    actual = np.zeros((S, L, min(E, B*k)), np.uint8)
    sizes = np.zeros((S, L), np.int16)
    for gi, g in enumerate(groups):
        lo, hi = offsets[gi:gi+2]
        for i in g:
            r = seqs[i]
            n = r['length']
            active[lo:lo+n] += 1
            truth = np.zeros((n, L, E), np.uint8)
            np.put_along_axis(truth, r['route'].astype(int), 1, -1)
            counts[lo:lo+n] += truth
        sizes[lo:hi] = (counts[lo:hi] > 0).sum(-1)
        order = np.argsort(-counts[lo:hi].astype(np.int16), axis=-1, kind='stable')
        actual[lo:hi] = order[..., :min(E, B*k)]
    meta = dict(L=L, E=E, k=k, groups=groups, offsets=offsets.tolist(), tokens=int(active.sum()), batch_steps=S)
    x = dict(actual=actual, asize=sizes, counts=counts, active=active, offsets=offsets)
    return meta, x


# from 代码/prefetch12_final_replay.py (base, cost and baseline part)
def attach_costs(meta, x, model, capacities=CAPACITIES, baseline=None):
    """Add roofline compute time, expert bytes and LRU/LFU baseline misses to x.

    baseline: optional {(c, 'lru'|'lfu'): misses} computed elsewhere (the TEST
    replay reads the same misses from paging() runs); otherwise they are
    replayed here with replay() modes 0 and 1.
    """
    dims = model_dims(model)
    x['expert_bytes'] = expert_bytes(dims['hidden'], dims['width'])
    x['compute'] = step_compute_ms(x['asize'], x['active'], dims['hidden'], dims['width'], meta['L'], meta['k'])
    if baseline is None:
        baseline = {}
        dummy = np.zeros((1, 1, 1), np.float32)
        empty = np.full(len(meta['groups']), -1, np.int64)
        for c in capacities:
            for policy, mode in (('lru', LRU), ('lfu', LFU)):
                baseline[c, policy] = replay(x['actual'], x['asize'], x['counts'], x['offsets'],
                                             c*meta['k'], mode, dummy, dummy, 0., 0, empty)[0]
    x['baseline'] = baseline
    return x


# from 代码/prefetch12_final_replay.py
def batch_scores(seqs, meta, m, line, head):
    """Batch retention scores: per-request source scores summed over live requests.

    The first step of each group uses the prompt prior (times 16 for H16);
    scores are normalized per step and layer.
    """
    L, E = meta['L'], meta['E']
    q = np.zeros((meta['batch_steps'], L, E), np.float32)
    scores = [source_scores(r['p'], m, line, head) for r in seqs]
    for gi, g in enumerate(meta['groups']):
        lo, hi = meta['offsets'][gi:gi+2]
        for i in g:
            r = seqs[i]
            q[lo+1:lo+r['length']] += scores[i]
        q[lo] = sum(seqs[i]['prior'] for i in g)*(16 if head == 'H16' else 1)
    q /= np.maximum(q.sum(-1, keepdims=True), 1e-12)
    return q


# from 代码/prefetch12_final_replay.py
def evaluate(meta, x, q, C, weight, m, cost, profile, unguarded=None, maintenance=None):
    """Time-guarded hybrid replay of one configuration.

    Batch-step time = compute + misses * load + paid predictor cost. The
    predictor is paid (cost[active]) at every m-th step after the first step
    of a group, maintenance cost on the other steps. weight < 0 means plain
    LRU. The 1.05 x LRU time guard is applied per group and the bound is
    checked. cost and maintenance are arrays indexed by live batch size.
    """
    load = x['expert_bytes']/PROFILES[profile]['link']*1000
    sums = lambda v: np.add.reduceat(v, x['offsets'][:-1])
    if weight < 0:
        ref = x['compute'] + x['baseline'][C, 'lru']*load
        other = x['compute'] + x['baseline'][C, 'lfu']*load
        return dict(duration=ref, predictor_ms=np.zeros_like(ref), miss=x['baseline'][C, 'lru'],
                    lru=ref, lfu=other, cuts=np.full(len(meta['groups']), -1),
                    overshoot=np.zeros(len(meta['groups'])), bound=1.05*sums(ref),
                    group_ms=sums(ref), group_lru=sums(ref), group_lfu=sums(other))
    empty = np.full(len(meta['groups']), -1, np.int64)
    if unguarded is None:
        unguarded = replay(x['actual'], x['asize'], x['counts'], x['offsets'], C*meta['k'], HYBRID, q, q, weight, 0, empty)
    schedule = np.zeros(len(x['active']), bool)
    for lo, hi in zip(x['offsets'][:-1], x['offsets'][1:]):
        schedule[lo+1:hi:m] = True
    paid = cost[x['active']]*schedule
    if maintenance is not None:
        paid += maintenance[x['active']]*(~schedule)
    lru = x['baseline'][C, 'lru']
    lfu = x['baseline'][C, 'lfu']
    cuts, over = first_cost_crossing(unguarded[0], lru, x['compute'], unguarded[3]*paid, x['offsets'], load)
    result = unguarded if np.all(cuts < 0) else replay(x['actual'], x['asize'], x['counts'], x['offsets'],
                                                       C*meta['k'], HYBRID, q, q, weight, 0, cuts)
    pred = result[3]*paid
    duration = x['compute'] + result[0]*load + pred
    ref = x['compute'] + lru*load
    other = x['compute'] + lfu*load
    bound = 1.05*sums(ref) + over + (cuts >= 0)*meta['L']*min(C*meta['k'], meta['E'])*load
    assert np.all(sums(duration) <= bound+1e-4), (float(np.max(sums(duration)-bound)), C, profile)
    return dict(duration=duration, predictor_ms=pred, miss=result[0], lru=ref, lfu=other,
                cuts=cuts, overshoot=over, bound=bound, group_ms=sums(duration),
                group_lru=sums(ref), group_lfu=sums(other))


# from 代码/prefetch12_final_replay.py
def stress(q, meta, condition, seed):
    """Stress a batch score tensor: lognormal noise per 64 steps or expert shuffle per group and layer."""
    if condition == 'clean':
        return q
    rng = np.random.default_rng(seed)
    out = np.empty_like(q)
    if condition == 'noise':
        for lo in range(0, len(q), 64):
            hi = min(len(q), lo+64)
            v = q[lo:hi]*np.exp(np.clip(rng.normal(0, 1, q[lo:hi].shape), -8, 8)).astype(np.float32)
            out[lo:hi] = v/np.maximum(v.sum(-1, keepdims=True), 1e-12)
    else:
        for lo, hi in zip(meta['offsets'][:-1], meta['offsets'][1:]):
            for j in range(meta['L']):
                out[lo:hi, j] = q[lo:hi, j][:, rng.permutation(meta['E'])]
    return out


def stress_seed(model_index, B, rep):
    """Seed of the noise/shuffle stress for one model, batch size and repeat."""
    return STRESS_SEED + 100003*model_index + 997*B + rep


# from 代码/prefetch12_final_replay.py (select, choose)
def choose(rows):
    """Validation choice with ties (within 1e-12 relative) resolved toward
    no prediction, LRU, lexicographic line, smaller refresh, smaller weight."""
    minimum = min(r['validation_mean_ms'] for r in rows)
    tol = 1e-12*max(1., abs(minimum))
    tied = [r for r in rows if r['validation_mean_ms'] <= minimum+tol]
    return min(tied, key=lambda r: (r['weight'] > 0, r['line'] != 'lru', r['line'], r['refresh'], r['weight']))


# from 代码/prefetch12_final_report.py (bootstrap)
def sequence_bootstrap_weights(seqs_by_model, draws, seed=2026111201):
    """Paired prompt/sample bootstrap for the TEST replay.

    Outer: the same pooled prompt multiplicities across all models and paired
    configurations. Inner: resample the generation samples of each sampled
    prompt within each model; all token steps of a sample stay together.
    seqs_by_model: {model: [{'id': prompt_id, ...}, ...]} in sequence order.
    Returns {model: [draws, sequences]}.
    """
    prompts = sorted({r['id'] for rr in seqs_by_model.values() for r in rr})
    ix = {p: i for i, p in enumerate(prompts)}
    rng = np.random.default_rng(seed)
    outer = rng.multinomial(len(prompts), np.full(len(prompts), 1/len(prompts)), draws)
    weights = {}
    for m, rr in seqs_by_model.items():
        counts = np.zeros((draws, len(rr)))
        for pid in sorted({r['id'] for r in rr}):
            members = [i for i, r in enumerate(rr) if r['id'] == pid]
            n = len(members)
            if n == 1:
                counts[:, members[0]] = outer[:, ix[pid]]
            else:
                for d in range(draws):
                    counts[d, members] = rng.multinomial(int(outer[d, ix[pid]])*n, np.full(n, 1/n))
        weights[m] = counts
    return weights


# from 代码/prefetch12_final_report.py (project)
def project(group_sums, meta, seqweights):
    """Per-draw mean batch-step time: each frozen group weighted by the mean
    multiplicity of its member sequences (no counterfactual rebatching)."""
    gw = np.stack([seqweights[:, g].mean(-1) for g in meta['groups']], 1)
    steps = np.diff(meta['offsets'])
    return (gw @ np.asarray(group_sums))/(gw @ steps)
