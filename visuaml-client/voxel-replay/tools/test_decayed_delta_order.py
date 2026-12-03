import unittest

import numpy as np
import torch

from bench_qwen35_decayed_write_order import predicted, write
from visuaml.fast_weights.delta_order import decayed_delta_write_commutator, delta_write_commutator


class DecayedDeltaOrderTests(unittest.TestCase):
    def test_orthogonal_writes_can_fail_to_commute_due_to_decay(self):
        state = torch.zeros(2, 1, dtype=torch.float64)
        a = torch.tensor([1., 0.], dtype=torch.float64)
        b = torch.tensor([0., 1.], dtype=torch.float64)
        x = y = torch.ones(1, dtype=torch.float64)
        one = torch.tensor(1., dtype=torch.float64)
        da, db = torch.tensor(.7, dtype=torch.float64), torch.tensor(.8, dtype=torch.float64)
        actual = write(write(state, a, x, one, da), b, y, one, db) - write(write(state, b, y, one, db), a, x, one, da)
        torch.testing.assert_close(actual, torch.tensor([[-.2], [.3]], dtype=torch.float64))
        torch.testing.assert_close(actual, predicted(state, a, b, x, y, one, one, da, db))
        no_decay = write(write(state, a, x, one, one), b, y, one, one) - write(write(state, b, y, one, one), a, x, one, one)
        torch.testing.assert_close(no_decay, torch.zeros_like(state))

    def test_library_matches_execution_and_reduces_to_no_decay(self):
        rng = np.random.default_rng(822)
        for _ in range(10):
            s = rng.normal(size=(4, 3))
            a, b = rng.normal(size=(2, 4))
            x, y = rng.normal(size=(2, 3))
            alpha, beta, da, db = .3, .7, .8, .95
            def update(z, key, value, rate, decay):
                z = decay*z
                return z + rate*np.outer(key, value-key@z)
            actual = update(update(s, a, x, alpha, da), b, y, beta, db) - update(update(s, b, y, beta, db), a, x, alpha, da)
            result = decayed_delta_write_commutator(s, a, x, alpha, da, b, y, beta, db)
            np.testing.assert_allclose(result, actual, atol=1e-12, rtol=1e-12)
            reduced = decayed_delta_write_commutator(s, a, x, alpha, 1, b, y, beta, 1)
            np.testing.assert_allclose(reduced, delta_write_commutator(s, a, x, alpha, b, y, beta), atol=1e-12, rtol=1e-12)
        with self.assertRaises(ValueError):
            decayed_delta_write_commutator(s, a, x, alpha, np.nan, b, y, beta, db)


if __name__ == '__main__':
    unittest.main()
