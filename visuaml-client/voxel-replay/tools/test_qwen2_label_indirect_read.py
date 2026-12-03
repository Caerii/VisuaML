import unittest
import torch
from bench_qwen2_label_indirect_read import terms

class AttentionDecompositionTests(unittest.TestCase):
    def test_routing_and_values_sum_to_exact_read_difference(self):
        p=torch.tensor([.2,.3,.5],dtype=torch.float64);q=torch.tensor([.4,.1,.5],dtype=torch.float64)
        v=torch.tensor([[1.,3.],[2.,-1.],[0.,4.]],dtype=torch.float64)
        w=torch.tensor([[2.,-1.],[1.,2.],[3.,3.]],dtype=torch.float64)
        r,x=terms(p,q,v,w)
        self.assertTrue(torch.allclose(r.sum(0)+x.sum(0),q@w-p@v,atol=1e-14))

if __name__=='__main__':unittest.main()
