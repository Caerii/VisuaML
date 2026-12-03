import unittest
import torch
from bench_multiwrite_certificates import certificate

class CertificateTests(unittest.TestCase):
    def test_cancellation_recovers_certificate(self):
        clean = torch.tensor([[2., 0.]])
        writes = torch.tensor([[[0., 3.]], [[0., -3.]]])
        _, tri, aggregate, signed, triangle_bound, aggregate_bound = certificate(clean,writes)
        self.assertLess(float(tri),0.)
        self.assertGreater(float(aggregate),0.)
        self.assertGreater(float(signed),0.)
        self.assertEqual(float(triangle_bound),6.)
        self.assertEqual(float(aggregate_bound),0.)

    def test_rival_specific_slack_detects_flip(self):
        clean = torch.tensor([[2., 0., -1.]])
        writes = torch.tensor([[[0., 3., 0.]]])
        _, tri, aggregate, signed, _, _ = certificate(clean,writes)
        self.assertLess(float(tri),0.)
        self.assertLess(float(aggregate),0.)
        self.assertLess(float(signed),0.)

if __name__ == '__main__': unittest.main()
