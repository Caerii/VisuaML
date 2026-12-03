import unittest
import torch
from torch.nn import functional as F
from bench_joint_query_bank_certificate import joint_bound,read,margins
from bench_attention_box_certificates import attention_box_slack
from train_hybrid_editable_memory import HybridMemory,episode

class JointCertificateTests(unittest.TestCase):
    @torch.no_grad()
    def test_reduces_and_bounds_simultaneous_moves(self):
        torch.manual_seed(84);model=HybridMemory().eval()
        item=episode(torch.Generator().manual_seed(85),8,.65,batch=4)
        a=model.prefill(item.keys,item.old,item.chart_a);b=model.prefill(item.keys,item.old,item.chart_b)
        offset=model.edit(a,item.replacements,4,.65);winner=model.logits(b).argmax(-1)
        old,_=attention_box_slack(model,b,offset,winner,.2)
        new,_=joint_bound(model,b,offset,winner,.2,0.)
        self.assertTrue(torch.allclose(old,new,atol=1e-10))
        _,lower=joint_bound(model,b,offset,winner,.2,.3)
        for _ in range(20):
            q=b.address+.2*F.normalize(torch.randn_like(b.address),dim=-1)
            k=b.address+.3*F.normalize(torch.randn_like(b.address),dim=-1)
            actual=margins(read(model,b,offset,q,k),winner)
            self.assertLess(float((lower-actual).max()),1e-5)

if __name__=='__main__':unittest.main()
