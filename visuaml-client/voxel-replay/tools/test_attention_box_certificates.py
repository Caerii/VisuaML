import itertools
import unittest
import torch
from bench_attention_box_certificates import box_attention_min,attention_box_slack
from bench_query_ball_certificates import read
from train_hybrid_editable_memory import HybridMemory,episode

class AttentionBoxTests(unittest.TestCase):
    def test_exact_box_corner_minimum(self):
        low=torch.tensor([[[-2.],[.1],[-.5],[1.]]],dtype=torch.float64)
        high=low+torch.tensor([[[.4],[.7],[1.2],[.3]]])
        for values in itertools.product((-1.,0.,1.),repeat=4):
            v=torch.tensor(values,dtype=torch.float64).reshape(1,4,1)
            bound=float(box_attention_min(low,high,v))
            corners=[]
            for bits in itertools.product((0,1),repeat=4):
                z=torch.where(torch.tensor(bits).reshape(1,4,1).bool(),high,low)
                corners.append(float((z.softmax(-2)*v).sum()))
            self.assertAlmostEqual(bound,min(corners),places=12)

    @torch.no_grad()
    def test_model_bound_at_random_queries(self):
        torch.manual_seed(1945); model=HybridMemory().eval()
        item=episode(torch.Generator().manual_seed(234),8,.65,batch=4)
        a=model.prefill(item.keys,item.old,item.chart_a);b=model.prefill(item.keys,item.old,item.chart_b)
        offset=model.edit(a,item.replacements,4,.65);winner=model.logits(b).argmax(-1)
        _,lower=attention_box_slack(model,b,offset,winner,.25)
        for _ in range(10):
            delta=.25*torch.nn.functional.normalize(torch.randn_like(b.address),dim=-1)
            out=read(model,b,b.address+delta,offset)
            margin=out.gather(-1,winner.unsqueeze(-1))-out
            self.assertLess(float((lower-margin).max()),1e-5)

if __name__=='__main__':unittest.main()
