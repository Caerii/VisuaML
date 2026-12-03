import unittest
from itertools import product

import numpy as np

from visuaml.fast_weights.query_ball import hybrid_margin_lower, one_hot_attention_margin_lower


class QueryBallTests(unittest.TestCase):
    def test_box_minimum_matches_corner_search(self):
        labels = np.array([0, 1, 1, 2, 3])
        lower = np.array([.03, .2, .02, .21, .01])
        upper = np.array([.3, .5, .13, .42, .07])
        for y in range(4):
            exact = one_hot_attention_margin_lower(lower, upper, labels, y, 4)
            for z in range(4):
                if z == y:
                    continue
                contrast = (labels == y).astype(float) - (labels == z)
                corners = [np.where(mask, upper, lower) for mask in product((False, True), repeat=len(labels))]
                brute = min(contrast @ w / w.sum() for w in corners)
                self.assertAlmostEqual(exact[z], brute, places=14)

    def test_zero_radius_is_exact_and_nonzero_radius_bounds_queries(self):
        g = np.random.default_rng(711)
        keys = g.normal(size=(5, 4))
        q = g.normal(size=4)
        state = g.normal(size=(4, 3))
        labels = np.array([0, 1, 2, 1, 0])
        t, alpha, scale, target = 1.75, .4, 2.5, 0
        def scores(q):
            weights = np.exp(t * (keys @ q))
            weight_by_class = (weights[:, None] * np.eye(3)[labels]).sum(0)/weights.sum()
            return scale*(alpha*weight_by_class+(1-alpha)*(q @ state))
        bound = hybrid_margin_lower(q, keys, labels, state, target, 0, t, alpha, scale)
        clean = scores(q)
        np.testing.assert_allclose(bound[1:], clean[target]-clean[1:])
        radius = .25
        bound = hybrid_margin_lower(q, keys, labels, state, target, radius, t, alpha, scale)
        for u in g.normal(size=(50,4)):
            result = scores(q+radius*u/np.linalg.norm(u))
            self.assertTrue(np.all(result[target]-result[1:] >= bound[1:]-1e-12))


if __name__ == "__main__":
    unittest.main()
