import unittest
import torch
from torch.nn import functional as F
from bench_query_certificate_adversary import attack,margin
from bench_query_ball_certificates import read
from train_hybrid_editable_memory import HybridMemory,episode

class AttackTests(unittest.TestCase):
    def test_attack_retains_start_and_respects_ball(self):
        torch.manual_seed(111)
        model=HybridMemory().eval()
        for p in model.parameters():p.requires_grad_(False)
        with torch.no_grad():
            data=episode(torch.Generator().manual_seed(193),8,.65,batch=3)
            a=model.prefill(data.keys,data.old,data.chart_a);b=model.prefill(data.keys,data.old,data.chart_b)
            offset=model.edit(a,data.replacements,4,.65);winner=model.logits(b).argmax(-1)
            start=F.normalize(torch.randn_like(b.address),dim=-1)
            initial=margin(read(model,b,b.address+.25*start,offset),winner)
        q,best=attack(model,b,offset,winner,.25,start)
        self.assertLessEqual(float((q-b.address).norm(dim=-1).max()),.250001)
        self.assertLessEqual(float((best-initial).max()),1e-6)

if __name__=='__main__':unittest.main()
