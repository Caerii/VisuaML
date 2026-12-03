import unittest

import torch
from transformers.models.qwen3_5.modeling_qwen3_5 import torch_recurrent_gated_delta_rule


class RecurrentRotationTests(unittest.TestCase):
    def test_nonzero_memory_and_general_orthogonal_bases(self):
        torch.manual_seed(315)
        for _ in range(5):
            q = torch.randn(1, 8, 2, 4)
            k = torch.randn_like(q)
            v = torch.randn(1, 8, 2, 3)
            g = -torch.rand(1, 8, 2)
            beta = torch.rand(1, 8, 2)
            state = torch.randn(1, 2, 4, 3)
            rotation, _ = torch.linalg.qr(torch.randn(4, 4))
            moved_state = torch.einsum('ij,bhjv->bhiv', rotation, state)
            def execute(query, key, initial):
                return torch_recurrent_gated_delta_rule(
                    query, key, v, g, beta, initial, True, use_qk_l2norm_in_kernel=True)
            original, final = execute(q, k, state)
            rewritten, moved_final = execute(q @ rotation.T, k @ rotation.T, moved_state)
            torch.testing.assert_close(rewritten, original, atol=2e-6, rtol=2e-5)
            torch.testing.assert_close(moved_final, torch.einsum('ij,bhjv->bhiv', rotation, final),
                                       atol=2e-6, rtol=2e-5)

    def test_gradient_transport_with_nonzero_initial_memory(self):
        torch.manual_seed(614)
        rotation, _ = torch.linalg.qr(torch.randn(4, 4))
        original = [torch.randn(1, 6, 2, 4), torch.randn(1, 6, 2, 4),
                    torch.randn(1, 6, 2, 3), -torch.rand(1, 6, 2),
                    torch.rand(1, 6, 2), torch.randn(1, 2, 4, 3)]
        original = [x.requires_grad_() for x in original]
        q, k, v, g, beta, state = original
        rewritten = [(q @ rotation.T).detach().requires_grad_(),
                     (k @ rotation.T).detach().requires_grad_(),
                     *[x.detach().clone().requires_grad_() for x in (v, g, beta)],
                     torch.einsum('ij,bhjv->bhiv', rotation, state).detach().requires_grad_()]

        def gradients(inputs):
            output, final = torch_recurrent_gated_delta_rule(
                *inputs[:5], inputs[5], True, use_qk_l2norm_in_kernel=True)
            objective = output.square().sum() + final.square().sum()
            return objective, torch.autograd.grad(objective, inputs)

        loss, source = gradients(original)
        moved_loss, moved = gradients(rewritten)
        torch.testing.assert_close(moved_loss, loss, atol=2e-5, rtol=2e-5)
        expected = (source[0] @ rotation.T, source[1] @ rotation.T,
                    *source[2:5], torch.einsum('ij,bhjv->bhiv', rotation, source[5]))
        for actual, wanted in zip(moved, expected, strict=True):
            torch.testing.assert_close(actual, wanted, atol=2e-5, rtol=3e-5)


if __name__ == '__main__':
    unittest.main()
