
"""CPU checks for constrained target and rival selection."""
import unittest

import numpy as np

import _visuaml_source  # noqa: F401
from visuaml.fast_weights import constrained_edit
from visuaml.fast_weights.contrast_sets import check_gradient, contrast_loss, exact_margin, select_rivals


class ConstrainedEditTest(unittest.TestCase):
    def test_keeps_exact_guard_even_with_a_misleading_gradient(self):
        result, report = constrained_edit(
            lambda x: x[:1], lambda _: np.ones((1, 1)),
            lambda x: 0.2 - x[:1], lambda _: np.zeros((1, 1)),
            [0.], goal=0.5, step_radius=0.25,
        )
        self.assertGreater(float(result[0]), 0.15)
        self.assertLessEqual(float(result[0]), 0.2 + 1e-8)
        self.assertTrue(all(row["worst_guard_violation"] < 1e-8 for row in report["receipts"]))
        self.assertFalse(report["feasible"])

    def test_caps_realized_step_and_preserves_already_satisfied_target(self):
        result, report = constrained_edit(
            lambda x: x, lambda _: np.eye(2), lambda _: [], lambda _: np.empty((0, 2)),
            [0., 0.3], goal=[0.75, 0.25], norm_cap=0.45, step_radius=0.3,
        )
        np.testing.assert_allclose(result, [0.45, 0.3])
        self.assertAlmostEqual(report["cap_reach"], 0.45)
        self.assertTrue(all(row["applied_step_norm"] <= 0.3 + 1e-8 for row in report["receipts"]))

    def test_rivals_are_stable_and_gradients_match_finite_differences(self):
        ids, _ = select_rivals([[1., 3., 3.]], [0], k=2)
        np.testing.assert_array_equal(ids, [[1, 2]])
        np.testing.assert_allclose(exact_margin([[1., 3., 3.]], [0]), [-2.])
        self.assertLess(check_gradient([[0.5, 1.25, -0.4], [0.3, 2.6, -1.4]], [1, 2], 2), 1e-7)

    def test_large_equal_logits_keep_loss_and_gradient_finite(self):
        loss, grad = contrast_loss([[1e300, 1e300]], [0])
        np.testing.assert_allclose(loss, [np.log(2)])
        np.testing.assert_allclose(grad, [[-0.5, 0.5]])


if __name__ == "__main__":
    unittest.main()
