import itertools
import unittest
import torch
from visuaml.fast_weights.attention_bounds import softmax_box_min

class AttentionBoundsTests(unittest.TestCase):
    def test_continuous_values_against_all_corners(self):
        generator=torch.Generator().manual_seed(493)
        for _ in range(25):
            low=torch.randn(4,generator=generator,dtype=torch.float64)
            high=low+torch.rand(4,generator=generator,dtype=torch.float64)*2
            values=torch.randn(4,generator=generator,dtype=torch.float64)
            left,right=softmax_box_min(low,high,values)
            corners=[float((torch.where(torch.tensor(bits).bool(),high,low).softmax(0)*values).sum())
                     for bits in itertools.product((0,1),repeat=4)]
            optimum=min(corners)
            self.assertLessEqual(float(left),optimum+1e-13)
            self.assertGreaterEqual(float(right),optimum-1e-13)
            self.assertLess(float(right-left),1e-12)

    def test_extreme_logits(self):
        low=torch.tensor([-2000.,-1000.],dtype=torch.float64)
        high=torch.tensor([2000.,1000.],dtype=torch.float64)
        lo,hi=softmax_box_min(low,high,torch.tensor([1.,-1.],dtype=torch.float64))
        self.assertAlmostEqual(float(lo),-1.,places=12)
        self.assertAlmostEqual(float(hi),-1.,places=12)

    def test_fixed_logits_and_invalid_intervals(self):
        z=torch.tensor([1.,-2.],dtype=torch.float64);v=torch.tensor([3.,-4.],dtype=torch.float64)
        low,high=softmax_box_min(z,z,v)
        self.assertAlmostEqual(float((low+high)/2),float((z.softmax(-1)*v).sum()),places=12)
        with self.assertRaises(ValueError):softmax_box_min(z,z-1,v)

if __name__=='__main__':unittest.main()
