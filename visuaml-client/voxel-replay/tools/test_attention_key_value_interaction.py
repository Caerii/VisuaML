import unittest

import numpy as np

from visuaml.fast_weights.attention_interaction import fixed_query_components, relocate_probability


class KeyValueInteractionTests(unittest.TestCase):
    def test_finite_edit_matches_full_softmax_and_four_way_factorial(self):
        logits = np.array([-2., .5, .1, 1., 3.])
        slot, dose = 2, -2.5
        p = np.exp(logits) / np.exp(logits).sum()
        shifted = logits.copy()
        shifted[slot] += dose
        reference = np.exp(shifted) / np.exp(shifted).sum()
        q = relocate_probability(p, slot, dose)
        np.testing.assert_allclose(q, reference, atol=1e-14)
        values = np.arange(15).reshape(5, 3) / 2.
        delta = np.arange(15).reshape(5, 3) / 5.
        key, value, mixed = fixed_query_components(p, q, values, delta)
        np.testing.assert_allclose(key + value + mixed, q @ (values + delta) - p @ values)
        np.testing.assert_allclose(mixed, q @ (values + delta) - q @ values -
                                   p @ (values + delta) + p @ values)

    def test_subnormal_mass_and_large_odds_are_stable(self):
        p = np.array([1., 1e-320, 0.])
        response = relocate_probability(p, 0, -1000.)
        np.testing.assert_allclose(response, [0., 1., 0.], atol=1e-100)
        np.testing.assert_array_equal(relocate_probability([1., 0.], 0, -1000.), [1., 0.])
        with self.assertRaises(ValueError):
            relocate_probability([1., -1.], 0, 2.)


if __name__ == "__main__":
    unittest.main()
