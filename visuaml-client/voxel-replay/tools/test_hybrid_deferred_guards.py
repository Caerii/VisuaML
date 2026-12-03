import unittest

import numpy as np

from bench_hybrid_deferred_guards import interval, lazy


class DeferredGuardTests(unittest.TestCase):
    def test_repair_adds_the_active_guard_and_drops_an_inactive_one(self):
        rows = np.array([[1., 1.], [-1., 0.], [0., -1.]])
        bounds = np.array([.4, -.15, -.8])
        point, rounds, used, _, risky = lazy(rows, bounds, target_rows=1, cap=.65)
        np.testing.assert_allclose(point, [.15,.25], rtol=0, atol=1e-12)
        self.assertEqual((rounds,used,risky), (2,2,1))

    def test_relaxed_overdose_rejects_before_adding_old_answer_guards(self):
        rows = np.array([[1., 0.], [0., 1.]])
        point, rounds, used, checks, _ = lazy(rows, np.array([.8, -.1]), target_rows=1, cap=.65)
        self.assertIsNone(point)
        self.assertEqual((rounds,used,checks), (1,1,0))

    def test_guard_interval_matches_both_rivals(self):
        low, high = interval(np.array([.6, .2, .1]),0,np.array([0.,1.,-1.]),1.)
        self.assertAlmostEqual(low,-.499)
        self.assertAlmostEqual(high,.399)


if __name__ == "__main__":
    unittest.main()
