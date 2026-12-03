"""Test time indexing, cancellation, and certificate scope."""

import unittest

import numpy as np

from bench_composed_edit_guards import least_norm_inequalities
from visuaml.fast_weights import update
from visuaml.fast_weights.edit_composition import (
    DeltaTape, certify_guard_rows, paired_read_shifts, transport_rank_one,
)


class EditCompositionTests(unittest.TestCase):
    def test_time_order_matches_full_state_replay(self):
        g = np.random.default_rng(123)
        k, q, v = g.normal(size=(4, 2)), g.normal(size=(4, 2)), g.normal(size=(4, 3))
        k /= np.linalg.norm(k, axis=1, keepdims=True)
        a, b = g.uniform(size=(2, 4))
        times = np.array([2, 0, 2])
        left, right = g.normal(size=(3, 2)), g.normal(size=(3, 3))
        predicted = transport_rank_one(k, a, b, q, times, left, right)
        clean = np.zeros((2, 3))
        edited = clean.copy()
        changes = []
        for i in range(len(k)):
            for j in np.flatnonzero(times == i):
                edited += np.outer(left[j], right[j])
            clean, edited = (update(state, k[i], v[i], a[i], b[i]) for state in (clean, edited))
            changes.append(q[i] @ (edited-clean))
        np.testing.assert_allclose(predicted.output_shift, changes, atol=1e-12)
        np.testing.assert_array_equal(predicted.coefficients[:2, [0, 2]], 0)

    def test_signed_cancellation_recovers_a_guard(self):
        keys, queries = np.zeros((2, 1)), np.ones((2, 1))
        a, b = np.ones(2), np.zeros(2)
        result = transport_rank_one(keys, a, b, queries, [0, 1], [[1], [1]], [[0, 4], [0, -4]])
        guard = certify_guard_rows([[2, 0], [2, 0]], [0, 0], result)
        np.testing.assert_array_equal(guard["separate"], [False, False])
        np.testing.assert_array_equal(guard["composed"], [False, True])
        np.testing.assert_array_equal(guard["target_specific"], [False, True])

    def test_stale_horizon_and_nonfinite_inputs_fail(self):
        with self.assertRaises(ValueError):
            transport_rank_one([[0]], [1], [0], [[1]], [1], [[1]], [[0, 2]])
        with self.assertRaises(ValueError):
            transport_rank_one([[0]], [1], [0], [[float("nan")]], [0], [[1]], [[0, 2]])

    def test_margin_solver_finds_boundary_and_refuses_infeasibility(self):
        actual = least_norm_inequalities(np.array([[1., 0.], [-1., 1.]]), np.array([1., 0.]))
        np.testing.assert_allclose(actual, [1., 1.])
        self.assertIsNone(least_norm_inequalities(np.array([[1.], [-1.]]), np.array([1., 1.])))


    def test_paired_split_closes_against_separate_replays(self):
        g = np.random.default_rng(943)

        def tape():
            k, q, v = g.normal(size=(5, 2)), g.normal(size=(5, 2)), g.normal(size=(5, 3))
            k /= np.linalg.norm(k, axis=1, keepdims=True)
            a, b = g.uniform(size=(2, 5))
            return DeltaTape(k, v, a, b, q, g.normal(size=(2, 3)))

        def replay(record):
            state = record.initial
            out = []
            for k, v, a, b, q in zip(record.keys, record.values, record.retention,
                                      record.strength, record.queries, strict=True):
                state = update(state, k, v, a, b)
                out.append(q @ state)
            return np.asarray(out)

        clean, changed = tape(), tape()
        split = paired_read_shifts(clean, changed)
        np.testing.assert_allclose(sum(split.values()), replay(changed) - replay(clean), atol=1e-12)
        self.assertTrue(all(np.any(v) for v in split.values()))
        for part in paired_read_shifts(clean, clean).values():
            np.testing.assert_array_equal(part, 0.)


if __name__ == "__main__":
    unittest.main()
