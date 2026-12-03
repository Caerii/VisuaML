import unittest

import torch

from bench_real_attention_adam_transport import AdamInOriginalCoordinates, BETA1, BETA2, EPS, LR


class AdamTransportTests(unittest.TestCase):
    def test_matches_torch_adam_and_transports_state(self):
        native = torch.nn.Parameter(torch.tensor([1., -2., 3.], dtype=torch.float64))
        scale = torch.tensor([.5, 1.3, 2.], dtype=torch.float64)
        moved = (native.detach() * scale).clone()
        custom = native.detach().clone()
        optimizer = torch.optim.Adam([native], lr=LR, betas=(BETA1, BETA2), eps=EPS, foreach=False)
        native_state, moved_state = AdamInOriginalCoordinates(), AdamInOriginalCoordinates()
        for gradient in (torch.tensor([.3, -.2, .5], dtype=torch.float64),
                         torch.tensor([-.1, .4, .2], dtype=torch.float64),
                         torch.tensor([.2, .1, -.3], dtype=torch.float64)):
            native.grad = gradient.clone()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            native_state.step((custom,), (gradient,), (1.,))
            moved_state.step((moved,), (gradient / scale,), (scale,))
            self.assertTrue(torch.allclose(custom, native.detach(), atol=1e-12, rtol=1e-12))
            self.assertTrue(torch.allclose(moved, native.detach() * scale, atol=1e-12, rtol=1e-12))


if __name__ == '__main__':
    unittest.main()
