"""Numerical checks of the fork estimators on synthetic arrays.

Ported from 结果/10-逐步预测上限/verify.py (no real fork outcomes needed).
"""
import unittest

import numpy as np

from moerp.ceiling import (branch_stats, summarize, bootstrap_weights, profile_fit, dense,
                           entropy, information_stats)


class StatisticsTests(unittest.TestCase):
    def test_anova_matches_direct_balanced(self):
        rng = np.random.default_rng(4)
        y = rng.normal(size=(17, 8, 3, 5))
        q = y.mean(1)
        w = y.var(1, ddof=1).sum(-1)
        dummy = np.zeros((17, 3, 4))
        b, s, *_ = summarize(q, w, dummy, dummy, np.arange(17), 17, np.ones((1, 17)))
        np.testing.assert_allclose(s[0], w.mean(0))
        np.testing.assert_allclose(b[0], q.var(0, ddof=1).sum(-1) - w.mean(0)/8)

    def test_negative_between_variance_is_not_clipped(self):
        q = np.full((10, 1, 2), .5)
        w = np.ones((10, 1))
        dummy = np.zeros((10, 1, 4))
        b, s, *_ = summarize(q, w, dummy, dummy, np.arange(10), 10, np.ones((1, 10)))
        self.assertLess(b[0, 0], 0)
        self.assertLess((b/(b+s))[0, 0], 0)

    def test_lobo_is_honest(self):
        # Each of 8 branches picks a different expert. In-sample top-1 = 1/8;
        # leave-one-out cannot select the unseen held-out expert with top-1.
        y = dense(np.arange(8).reshape(8, 1, 1), 8)
        q, w, r, c = branch_stats(y, 1)
        np.testing.assert_allclose(r[0], [.125, .25, .5, 1])
        self.assertEqual(c[0, 0], 0)
        self.assertEqual(c[0, 3], 1)
        np.testing.assert_allclose(w, 8/7*(1 - np.square(q).sum(-1)))

    def test_prompt_weights_keep_all_forks_together(self):
        weights = bootstrap_weights(9, 100)
        np.testing.assert_array_equal(weights.sum(1), np.full(101, 9))
        np.testing.assert_array_equal(weights, bootstrap_weights(9, 100))
        # Two fork states for prompt 0 receive exactly the same multiplicity.
        ids = np.array([0, 0, 1, 2, 3, 4, 5, 6, 7, 8])
        np.testing.assert_array_equal(weights[:, ids][:, 0], weights[:, ids][:, 1])

    def test_profile_fit_recovers_exponential(self):
        h = np.array([0, 1, 2, 4, 8, 16, 32, 64])
        f = profile_fit((.2 + .8*np.exp(-h/5.))[None], h)
        self.assertLess(abs(f['tau'][0]-5), .04)
        self.assertLess(f['rmse'][0], .002)
        f = profile_fit((.3 + .4*np.exp(-h/20.))[None], h)
        self.assertLess(abs(f['tau'][0]-20), .15)
        self.assertFalse(f['at_boundary'][0])

    def test_information_jackknife_matches_explicit_leave_one(self):
        rng = np.random.default_rng(8)
        y = rng.integers(0, 2, size=(19, 8, 3, 5)).astype(float)
        q = y.mean(1)
        ip, ij, hg, n = information_stats(q, np.arange(19), 19, np.ones((1, 19)))
        leave = np.stack([entropy(np.delete(y, b, axis=1).mean(1)).sum(-1) for b in range(8)]).mean(0)
        hp = entropy(q).sum(-1)
        np.testing.assert_allclose(ip[0], entropy(q.mean(0)).sum(-1) - hp.mean(0))
        np.testing.assert_allclose(ij[0], entropy(q.mean(0)).sum(-1) - (8*hp - 7*leave).mean(0))
        f = profile_fit((3. + 9.*np.exp(-np.array([0, 1, 2, 4, 8, 16, 32, 64])/7))[None],
                        [0, 1, 2, 4, 8, 16, 32, 64], upper=None)
        self.assertLess(abs(f['tau'][0]-7), .06)


if __name__ == '__main__':
    unittest.main()
