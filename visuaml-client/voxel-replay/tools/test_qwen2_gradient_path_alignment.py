import unittest
import torch
from bench_qwen2_gradient_path_alignment import dot
from bench_qwen2_attention_gradient_edits import directions

class PathAlignmentTests(unittest.TestCase):
    def test_truncated_descent_can_raise_full_objective(self):
        q=torch.tensor([1.,0.]); k=torch.tensor([[1.,0.]])
        full=(torch.tensor([-1.,0.]),torch.tensor([[-1.,0.]]))
        partial=(torch.tensor([1.,0.]),torch.tensor([[1.,0.]]))
        self.assertGreater(float(dot(full,directions(*partial),q,k)),0.)
        self.assertLess(float(dot(full,directions(*full),q,k)),0.)
        self.assertLess(float(dot(partial,directions(*partial),q,k)),0.)

if __name__=='__main__':unittest.main()
