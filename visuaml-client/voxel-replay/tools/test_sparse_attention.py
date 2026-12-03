import unittest

import torch

from visuaml.fast_weights.sparse_attention import sparse_attention_components


class SparseAttentionTests(unittest.TestCase):
    def test_compressed_softmax_matches_dense_factorial_and_backward(self):
        rng = torch.Generator().manual_seed(8235)
        logits = torch.randn(2, 9, generator=rng, dtype=torch.float64)
        baseline = logits.softmax(-1)
        values = torch.randn(2, 9, 5, generator=rng, dtype=torch.float64)
        slots = [0, 3, 7]
        rest = [1, 2, 4, 5, 6, 8]
        key = torch.randn(2, len(slots), generator=rng, dtype=torch.float64, requires_grad=True)
        value = torch.randn(2, len(slots), 5, generator=rng, dtype=torch.float64, requires_grad=True)
        key_pad = torch.zeros_like(logits)
        key_pad[:, slots] = key
        value_pad = torch.zeros_like(values)
        value_pad[:, slots] = value
        moved = (logits + key_pad).softmax(-1)
        read = lambda p, v: (p.unsqueeze(-1)*v).sum(dim=-2)
        untouched = (baseline[:, rest].sum(-1), read(baseline[:, rest], values[:, rest]))
        got = sparse_attention_components(baseline[:, slots], values[:, slots], untouched, key, value)
        clean = read(baseline, values)
        k = read(moved, values)
        v = read(baseline, values+value_pad)
        joined = read(moved, values+value_pad)
        expected = k-clean, v-clean, joined-k-v+clean
        for each, reference in zip(got, expected, strict=True):
            torch.testing.assert_close(each, reference, rtol=1e-12, atol=1e-12)
        cached = torch.autograd.grad(sum(got).square().sum(), (key, value), retain_graph=True)
        dense = torch.autograd.grad((joined-clean).square().sum(), (key, value))
        for each, reference in zip(cached, dense, strict=True):
            torch.testing.assert_close(each, reference, rtol=1e-12, atol=1e-12)

    def test_all_mass_edited_handles_absent_remainder(self):
        p = torch.tensor([.4, .6])
        old = torch.tensor([[2.], [1.]])
        key, value, mixed = sparse_attention_components(p, old, (torch.tensor(0.), torch.zeros(1)),
                                                         torch.zeros(2), torch.ones(2, 1))
        torch.testing.assert_close(key, torch.zeros(1))
        torch.testing.assert_close(value, torch.ones(1))
        torch.testing.assert_close(mixed, torch.zeros(1))


if __name__ == "__main__":
    unittest.main()
