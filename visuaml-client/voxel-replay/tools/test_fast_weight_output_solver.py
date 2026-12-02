
import unittest

import numpy as np

from fast_weight_output_solver import address_basis, bounded_step
from fast_weight_protected_capacity import run


class OutputSolverTest(unittest.TestCase):
    def test_address_basis_protects_shared_directions(self):
        target = np.asarray([[1., 2., 0.], [1., 0., 3.]])
        guards = np.asarray([[1., 0., 0.], [2., 0., 0.]])
        basis, geometry = address_basis(target, guards, 2)
        np.testing.assert_allclose(guards @ basis, 0.)
        np.testing.assert_allclose(basis.T @ basis, np.eye(2))
        self.assertEqual(geometry["protected_rank"], 1)
        self.assertEqual(geometry["edit_rank"], 2)
        np.testing.assert_allclose(geometry["free_address_fractions"], [2 / np.sqrt(5), 3 / np.sqrt(10)])

    def test_full_guard_span_and_rank_limits(self):
        targets = np.eye(3)
        basis, geometry = address_basis(targets, targets, 2)
        np.testing.assert_equal(basis, 0.)
        self.assertEqual(geometry["edit_rank"], 0)
        _, geometry = address_basis(targets, targets[:0], 1)
        self.assertEqual(geometry["edit_rank"], 1)

    def test_minimum_step_repairs_target_and_holds_guard(self):
        target, guards = np.array([[1., 1., 0.]]), np.array([[1., 0., 0.]])
        step, error = bounded_step(target, np.array([-1.]), guards, np.array([0.5]), 0.5, 3.)
        np.testing.assert_allclose(step, [-0.5, 2., 0.])
        self.assertLess(error, 1e-12)

    def test_step_reports_unreachable_constraints_before_clipping(self):
        jac = np.array([[1., 0.]])
        step, residual = bounded_step(jac, np.array([-3.5]), jac, np.array([0.]), 0.5, 0.75)
        self.assertAlmostEqual(residual, np.sqrt(8))
        self.assertAlmostEqual(np.linalg.norm(step), 0.75)

    def test_capacity_sweep_exposes_collisions(self):
        result = run(70213)
        self.assertAlmostEqual(result["conflicting_repeated_key_residual"], np.sqrt(2))
        self.assertTrue(any(row["feasible_without_cap"] for row in result["rows"]))
        for row in result["rows"]:
            self.assertLess(row["protected_error"], 1e-8)
            if row["guards"] == 16:
                self.assertFalse(row["feasible_without_cap"])


if __name__ == "__main__":
    unittest.main()
