"""Frozen step scorer: single-realization, unmasked binary expert targets.

Input p [positions, experts] must contain activation probabilities, not weights
summing to one. Target is integer top-k ids. Brier averages over experts;
recall and precision average over the k selections (they are equal because
both sets have size k). Prediction top-k ties use the stable ascending expert
id. No fitting happens in this module. Compare candidates on identical
positions; bootstrap whole prompt clusters, keeping all samples and positions
of a prompt together.
"""
# from 代码/step_scorer_v1.py (the research code pinned its SHA-256; the logic is unchanged)
import numpy as np

HORIZONS = (1, 2, 4, 8, 16, 32, 64)
SEGMENTS = ('early', 'middle', 'late')


def score(p, target):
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


def cluster_sums(values, prompt_index, count):
    out = np.zeros((count, values.shape[1]+1), dtype=np.float64)
    np.add.at(out[:, :-1], prompt_index, values)
    np.add.at(out[:, -1], prompt_index, 1)
    return out


def paired_ci(candidate, baseline, seed=20261105, draws=1000):
    assert candidate.shape == baseline.shape
    np.testing.assert_array_equal(candidate[:, -1], baseline[:, -1])
    use = candidate[:, -1] > 0
    c, b = candidate[use], baseline[use]
    delta = c[:, :-1]-b[:, :-1]
    rng = np.random.default_rng(seed)
    values = np.empty((draws, delta.shape[1]))
    for i in range(draws):
        chosen = rng.integers(0, len(c), len(c))
        values[i] = delta[chosen].sum(axis=0)/c[chosen, -1].sum()
    return np.quantile(values, [.025, .975], axis=0)
