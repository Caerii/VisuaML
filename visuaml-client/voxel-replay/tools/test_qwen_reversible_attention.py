"""Test private trial rejection, direction refresh, and the total dose cap."""

import unittest

import numpy as np

from qwen_reversible_attention import search


class ReversibleSearchTests(unittest.TestCase):
    def test_backtracks_and_recomputes_after_acceptance(self):
        origin = np.zeros((1, 2), dtype=np.float32)
        seen = []

        def probe(point):
            x = float(point[0, 0])
            return np.array([x - 0.8, x - 0.8, 0.9 - x, 1.]), x <= 0.9

        def jacobian(point):
            seen.append(point.copy())
            return np.array([[1., 0.], [1., 0.], [0., 1.], [0., 1.]])

        chosen, _, receipt = search(origin, probe, jacobian, cap=2., radius=2., rounds=4)
        self.assertTrue(any(not trial["protected"] for row in receipt["history"] for trial in row["trials"]))
        self.assertTrue(any(trial["accepted"] for row in receipt["history"] for trial in row["trials"]))
        self.assertGreater(len(seen), 1)
        self.assertGreater(float(chosen[0, 0]), float(seen[0][0, 0]))
        np.testing.assert_array_equal(origin, np.zeros_like(origin))

    def test_no_trial_can_exceed_total_budget(self):
        origin = np.zeros((1, 2), dtype=np.float32)

        def probe(point):
            return np.array([point[0, 0] - 20., point[0, 0] - 20., 1., 1.]), True

        rows = np.array([[1., 0.], [1., 0.], [0., 1.], [0., 1.]])
        chosen, _, receipt = search(origin, probe, lambda _: rows, cap=0.25, radius=10.)
        self.assertLessEqual(float(np.linalg.norm(chosen)), 0.25)
        self.assertTrue(all(trial["norm"] <= 0.25 for row in receipt["history"] for trial in row["trials"]))

    def test_all_four_target_tokens_take_part_in_acceptance(self):
        origin = np.zeros((1, 4), dtype=np.float32)

        def probe(point):
            return np.concatenate((point.ravel() - .5, [1., 1.])), True

        rows = np.concatenate((np.eye(4), np.zeros((2, 4))))
        point, _, _ = search(origin, probe, lambda _: rows, target_count=4)
        self.assertTrue(np.all(point > .5))


if __name__ == "__main__":
    unittest.main()
