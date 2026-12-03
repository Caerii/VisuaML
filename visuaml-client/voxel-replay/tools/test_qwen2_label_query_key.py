import unittest
import torch
from bench_qwen2_label_query_key import query_key_parts,read

class QueryKeyTests(unittest.TestCase):
    def test_order_averaged_components_reconstruct_routing(self):
        q0=torch.tensor([1.,0.],dtype=torch.float64);q1=torch.tensor([0.,1.],dtype=torch.float64)
        k0=torch.tensor([[1.,0.],[0.,1.]],dtype=torch.float64);k1=k0+.2
        v=torch.tensor([[2.,3.],[-1.,4.]],dtype=torch.float64)
        q,k=query_key_parts(q0,q1,k0,k1,v,.5)
        self.assertTrue(torch.allclose(q+k,read(q1,k1,v,.5)-read(q0,k0,v,.5),atol=1e-14))

if __name__=='__main__':unittest.main()
