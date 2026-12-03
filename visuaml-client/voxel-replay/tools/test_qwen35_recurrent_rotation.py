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


if __name__ == '__main__':
    unittest.main()
