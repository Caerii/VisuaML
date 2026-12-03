import unittest
import torch
from bench_query_ball_certificates import read, robust_slacks
from train_hybrid_editable_memory import HybridMemory, episode

class QueryBallTests(unittest.TestCase):
    @torch.no_grad()
    def test_bounds_observed_margins_and_native_parity(self):
        torch.manual_seed(394)
        model=HybridMemory().eval()
        data=episode(torch.Generator().manual_seed(392),8,.65,batch=3)
        state=model.prefill(data.keys,data.old,data.chart_a)
        source=model.prefill(data.keys,data.old,data.chart_b)
        offset=model.edit(source,data.replacements,4,.65)
        q=state.address
        original=read(model,state,q,offset)
        self.assertTrue(torch.allclose(original,model.logits(state,offset),atol=1e-5))
        winner=model.logits(state).argmax(-1)
        slack,margin,bound=robust_slacks(model,state,offset,original,winner,.2)
        moved=q+.2*torch.nn.functional.normalize(torch.randn_like(q),dim=-1)
        after=read(model,state,moved,offset)
        actual=after.gather(-1,winner.unsqueeze(-1))-after
        self.assertLess(float((margin-actual-.2*bound).max()),1e-5)
        self.assertFalse(bool(((slack>1e-4)&(after.argmax(-1)!=winner)).any()))

if __name__=='__main__': unittest.main()
