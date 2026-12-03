import unittest

import numpy as np

import _visuaml_source  # noqa: F401
from visuaml.fast_weights import response_weighted_step


class ResponseWeightedStepTests(unittest.TestCase):
    def test_response_space_agrees_with_dense_reference(self):
        rng = np.random.default_rng(8743)
        targets, guards, desired = rng.normal(size=(3, 20)), rng.normal(size=(2, 20)), rng.normal(size=3)
        weight, ridge = 3., .2
        expected = np.linalg.solve(targets.T @ targets + weight * guards.T @ guards + ridge * np.eye(20),
                                   targets.T @ desired)
        actual, receipt = response_weighted_step(targets, desired, guards, radius=10.,
                                                  guard_weight=weight, ridge=ridge)
        np.testing.assert_allclose(actual, expected, atol=1e-12)
        self.assertEqual(receipt["gram_width"], 5)

    def test_radius_uses_constrained_optimum_instead_of_clipping(self):
        targets = np.array([[1., 1.]])
        guards = np.array([[1., 0.]])
        radius, weight, ridge = .5, 5., .05
        unconstrained, _ = response_weighted_step(targets, [1.], guards, radius=10.,
                                                   guard_weight=weight, ridge=ridge)
        clipped = unconstrained * radius / np.linalg.norm(unconstrained)
        constrained, receipt = response_weighted_step(targets, [1.], guards, radius=radius,
                                                        guard_weight=weight, ridge=ridge)
        self.assertAlmostEqual(np.linalg.norm(constrained), radius, places=12)
        stationarity = (targets.T @ (targets @ constrained - 1.) +
                        weight * guards.T @ guards @ constrained + receipt["dual_shift"] * constrained)
        np.testing.assert_allclose(stationarity, 0., atol=1e-12)
        clipped_objective = float(np.linalg.norm(targets @ clipped - 1.) ** 2 +
                                  weight * np.linalg.norm(guards @ clipped) ** 2 + ridge * radius ** 2)
        self.assertLess(receipt["objective"], clipped_objective)

    def test_zero_radius_and_rank_deficiency(self):
        targets = np.array([[1., 0., 0.], [1., 0., 0.]])
        guards = np.empty((0, 3))
        zero, _ = response_weighted_step(targets, [1., 1.], guards, radius=0.)
        np.testing.assert_array_equal(zero, 0.)
        actual, _ = response_weighted_step(targets, [1., 1.], guards, radius=.4)
        np.testing.assert_allclose(actual, [.4, 0., 0.], atol=1e-10)


if __name__ == "__main__":
    unittest.main()
