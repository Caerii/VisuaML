import unittest
import torch
from bench_qwen2_attention_gradient_edits import directions

class GradientDirectionTests(unittest.TestCase):
    def test_negative_direction_respects_per_vector_norm(self):
        q=torch.tensor([3.,4.]);k=torch.tensor([[0.,2.],[0.,0.]])
        qd,kd=directions(q,k)
        self.assertAlmostEqual(float(qd.norm()),1.)
        self.assertAlmostEqual(float(kd[0].norm()),1.)
        self.assertEqual(float(kd[1].norm()),0.)
        self.assertLess(float((q*qd).sum()),0.)
        self.assertLess(float((k[0]*kd[0]).sum()),0.)

if __name__=='__main__':unittest.main()
