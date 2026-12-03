import unittest

import torch

from optimizer_basis_transport import ChannelBasis, MonomialAdamW


class MonomialAdamWTests(unittest.TestCase):
    def test_mid_training_rewrite_matches_stock_adamw(self):
        torch.manual_seed(621)
        dtype = torch.float64
        encoder = torch.nn.Parameter(torch.randn(3, 4, dtype=dtype))
        readout = torch.nn.Parameter(torch.randn(2, 3, dtype=dtype))
        native = [encoder, readout]
        optimizer = torch.optim.AdamW(native, lr=.013, betas=(.8, .93), eps=.07,
                                      weight_decay=.23, foreach=False)
        inputs = [torch.randn(7, 4, dtype=dtype) for _ in range(9)]
        targets = [torch.randn(7, 2, dtype=dtype) for _ in range(9)]

        def loss(parameters, i):
            e, r = parameters
            return ((inputs[i] @ e.T @ r.T - targets[i]) ** 2).mean()

        for i in range(4):
            optimizer.zero_grad()
            loss(native, i).backward()
            optimizer.step()

        # Include a sign change, a nontrivial permutation, and unequal scales.
        gauge = torch.tensor([[0., -2., 0.], [0., 0., .5], [1.5, 0., 0.]], dtype=dtype)
        basis = ChannelBasis.from_matrix(gauge)
        executable = [torch.nn.Parameter(p.detach().clone()) for p in basis.factors(*native)]
        migrated = MonomialAdamW(optimizer, native, executable, basis)
        torch.testing.assert_close(loss(native, 4), loss(executable, 4), atol=1e-12, rtol=1e-12)

        for i in range(4, 9):
            optimizer.zero_grad()
            for p in executable:
                p.grad = None
            loss(native, i).backward()
            loss(executable, i).backward()
            optimizer.step()
            migrated.step()
            for actual, expected in zip(executable, basis.factors(*native), strict=True):
                torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
            torch.testing.assert_close(loss(native, i), loss(executable, i), atol=1e-12, rtol=1e-12)

    def test_rejects_wrong_optimizer_ownership(self):
        p = torch.nn.Parameter(torch.ones(2, 2))
        q = torch.nn.Parameter(torch.ones(2, 2))
        other = torch.nn.Parameter(torch.ones(2, 2))
        opt = torch.optim.AdamW([p, q])
        with self.assertRaisesRegex(ValueError, 'source must match'):
            MonomialAdamW(opt, [other, q], [other, q], ChannelBasis.from_matrix(torch.eye(2)))


if __name__ == '__main__':
    unittest.main()
