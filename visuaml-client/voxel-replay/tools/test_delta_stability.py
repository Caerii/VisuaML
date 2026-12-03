import unittest

import numpy as np

from visuaml.fast_weights.delta_stability import delta_difference_gain


class DeltaStabilityTests(unittest.TestCase):
    def test_operator_norm_matches_independent_svd(self):
        rng = np.random.default_rng(49)
        for dimension in (1, 2, 7):
            for _ in range(20):
                key = rng.normal(size=dimension)
                strength, decay = rng.uniform(-2, 2, size=2)
                matrix = decay*(np.eye(dimension)-strength*np.outer(key, key))
                expected = np.linalg.svd(matrix, compute_uv=False)[0]
                self.assertAlmostEqual(delta_difference_gain(key, strength, decay), expected, places=11)

    def test_zero_key_and_invalid_values(self):
        self.assertEqual(delta_difference_gain([0., 0.], 1., .8), .8)
        with self.assertRaises(ValueError):
            delta_difference_gain([], 1., .8)
        with self.assertRaises(ValueError):
            delta_difference_gain([float('nan')], 1., .8)


if __name__ == '__main__':
    unittest.main()
