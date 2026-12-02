import unittest

import numpy as np

from fast_weight_math import contributions, effective_queries, multi_query_edit, protected_edit, transition, update


class FastWeightMathTest(unittest.TestCase):
    def test_unrolled_reads_and_backpropagated_queries(self):
        rng = np.random.default_rng(7)
        keys = rng.normal(size=(8, 4))
        keys /= np.linalg.norm(keys, axis=1, keepdims=True)
        values = rng.normal(size=(8, 3))
        decay, beta = rng.uniform(0.6, 1, 8), rng.uniform(0, 1, 8)
        queries = rng.normal(size=(8, 4))
        initial = rng.normal(size=(4, 3))
        state, unforced = initial, initial
        addresses = effective_queries(keys, decay, beta, queries)
        for t, (k, v, a, b) in enumerate(zip(keys, values, decay, beta)):
            state = update(state, k, v, a, b)
            unforced = a * (unforced - b * np.outer(k, k @ unforced))
            np.testing.assert_allclose(addresses[t] @ initial, queries[t] @ unforced)
        starting, writes = contributions(initial, keys, values, decay, beta, queries[-1])
        np.testing.assert_allclose(starting + writes.sum(axis=0), queries[-1] @ state)

    def test_minimum_norm_protects_duplicate_queries(self):
        query = np.array([1, 1, 0.])
        guard = np.array([[1, 0, 0.], [3, 0, 0.]])
        desired = np.array([2., -1.])
        fit = protected_edit(query, desired, guard)
        self.assertEqual(fit.protected_rank, 1)
        np.testing.assert_allclose(query @ fit.matrix, desired)
        np.testing.assert_allclose(guard @ fit.matrix, 0)
        self.assertEqual(np.linalg.matrix_rank(fit.matrix), 1)
        self.assertGreater(np.linalg.norm(fit.matrix + np.outer([0, 0, 1.], desired)), np.linalg.norm(fit.matrix))

    def test_detects_unreachable_and_trivial_edits(self):
        q = np.array([1., 0.])
        self.assertIsNone(protected_edit(q, [1], [q]).matrix)
        np.testing.assert_equal(protected_edit(q, [0], [q]).matrix, 0)
        matrix, rank, residual = multi_query_edit(np.stack([q, q]), np.array([[0], [1]]))
        self.assertIsNone(matrix)
        self.assertEqual(rank, 1)
        self.assertAlmostEqual(residual, 2**-0.5)

    def test_multi_query_minimum_norm(self):
        a = np.array([[1., 0, 0], [0, 2, 0]])
        b = np.array([[1., 2], [3, 4]])
        matrix, rank, error = multi_query_edit(a, b)
        self.assertEqual(rank, 2)
        self.assertLess(error, 1e-12)
        np.testing.assert_allclose(a @ matrix, b)
        np.testing.assert_equal(matrix[-1], 0)


if __name__ == "__main__":
    unittest.main()
