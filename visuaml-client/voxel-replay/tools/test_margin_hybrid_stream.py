import unittest
import numpy as np
from bench_margin_hybrid_stream import project_halfspaces


class ProjectionTests(unittest.TestCase):
    def test_projection_with_coupled_constraints(self):
        a = np.array([[1., 0.], [1., 1.]])
        x, status, _ = project_halfspaces(a, np.array([1., 3.]), max_sweeps=2000)
        self.assertEqual(status, 'converged')
        np.testing.assert_allclose(x, [1.5, 1.5], atol=1e-5)

    def test_impossible_zero_influence_fails_closed(self):
        x, status, _ = project_halfspaces(np.zeros((1, 2)), np.ones(1))
        self.assertIsNone(x)
        self.assertEqual(status, 'zero_influence')

    def test_opposing_constraints_are_not_called_infeasible(self):
        x, status, _ = project_halfspaces(np.array([[1.], [-1.]]), np.array([1., 1.]), max_sweeps=10)
        self.assertIsNone(x)
        self.assertEqual(status, 'not_converged')


if __name__ == '__main__':
    unittest.main()
