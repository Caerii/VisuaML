"""Compare the order formula to independently executed delta writes."""

import unittest

import numpy as np

from visuaml.fast_weights.delta_order import delta_write_commutator


class DeltaOrderTests(unittest.TestCase):
    def test_matches_sequential_writes_at_unequal_strengths(self):
        generator = np.random.default_rng(3097)
        for _ in range(30):
            state = generator.normal(size=(6, 4))
            a, b = generator.normal(size=(2, 6))
            x, y = generator.normal(size=(2, 4))
            alpha, beta = generator.uniform(0, 1, size=2)

            def write(current, key, value, strength):
                return current + strength * np.outer(key, value - key @ current)

            forward = write(write(state, a, x, alpha), b, y, beta)
            reverse = write(write(state, b, y, beta), a, x, alpha)
            predicted = delta_write_commutator(state, a, x, alpha, b, y, beta)
            np.testing.assert_allclose(predicted, forward - reverse, atol=1e-12)

    def test_orthogonal_keys_commute_and_shared_keys_can_conflict(self):
        state = np.zeros((2, 1))
        a = [1, 0]
        np.testing.assert_array_equal(
            delta_write_commutator(state, a, [1], 1, [0, 1], [3], 1), state)
        np.testing.assert_array_equal(
            delta_write_commutator(state, a, [1], 1, a, [3], 1), [[2], [0]])

    def test_rejects_nonfinite_or_incompatible_operands(self):
        for state in (np.zeros((1, 2)), [[np.nan], [0]]):
            with self.subTest(state=state), self.assertRaises(ValueError):
                delta_write_commutator(state, [1, 0], [1], 1, [0, 1], [3], 1)


if __name__ == "__main__":
    unittest.main()
