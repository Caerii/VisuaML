import unittest

import torch

from bench_qwen_gqa_adamw_migration import DirectTransport, adamw


class DirectTransportTests(unittest.TestCase):
    def test_matches_stock_adamw_after_nonzero_warmup(self):
        native = torch.nn.Parameter(torch.tensor([.3, -.7, .2], dtype=torch.float64))
        optimizer = adamw([native])
        for target in (.1, .8):
            optimizer.zero_grad()
            ((native-target)**2).sum().backward()
            optimizer.step()
        factor = torch.tensor([.5, -2., 1.3], dtype=torch.float64)
        rewritten = torch.nn.Parameter(native.detach()*factor)
        migrated = DirectTransport([rewritten], optimizer, [native], [factor])
        for target in (-.4, .2, .6):
            optimizer.zero_grad()
            rewritten.grad = None
            ((native-target)**2).sum().backward()
            ((rewritten/factor-target)**2).sum().backward()
            optimizer.step()
            migrated.step()
            torch.testing.assert_close(rewritten, native*factor, rtol=1e-12, atol=1e-12)


if __name__ == '__main__':
    unittest.main()
