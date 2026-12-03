import unittest

import numpy as np

import _visuaml_source  # noqa: F401
from visuaml.fast_weights import linear_guard_limit, response_weighted_step


class LinearGuardLimitTests(unittest.TestCase):
    def test_witness_matches_boundary_and_independent_angle_search(self):
        angles = np.linspace(-np.pi, np.pi, 500_001)
        radius = 2.
        circle = radius * np.stack((np.cos(angles), np.sin(angles)))
        target = np.array([3., 4.])
        guard = np.array([-2., 0.])
        for tolerance in (.75, 3., 5.):
            value, edit = linear_guard_limit(target, guard, radius=radius, guard_tolerance=tolerance)
            sampled = target @ circle[:, np.abs(guard @ circle) <= tolerance]
            self.assertLessEqual(abs(guard @ edit), tolerance + 1e-14)
            self.assertLessEqual(np.linalg.norm(edit), radius + 1e-14)
            self.assertAlmostEqual(value, float(target @ edit))
            self.assertGreaterEqual(value + 1e-14, float(sampled.max()))
            self.assertLess(value - sampled.max(), 1e-4)

    def test_free_and_blocked_directions(self):
        self.assertAlmostEqual(linear_guard_limit([3., 4.], [3., 0.], radius=2.)[0], 8.)
        self.assertAlmostEqual(linear_guard_limit([3., 4.], [0., 0.], radius=2.)[0], 10.)
        self.assertAlmostEqual(linear_guard_limit([3., 0.], [3., 0.], radius=2.)[0], 0.)
        self.assertAlmostEqual(linear_guard_limit([3., 4.], [1., 1.], radius=0.)[0], 0.)

    def test_rotation_and_guard_units_preserve_physical_witness(self):
        rng = np.random.default_rng(380)
        target = rng.normal(size=8)
        guard = target + 0.25 * rng.normal(size=8)
        basis = np.linalg.qr(rng.normal(size=(8, 8)))[0]
        value, edit = linear_guard_limit(target, guard, radius=2., guard_tolerance=.1)
        rotated_value, rotated_edit = linear_guard_limit(
            basis.T @ target, 100. * (basis.T @ guard), radius=2., guard_tolerance=10.
        )
        self.assertAlmostEqual(value, rotated_value)
        np.testing.assert_allclose(edit, basis @ rotated_edit, atol=1e-14)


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
