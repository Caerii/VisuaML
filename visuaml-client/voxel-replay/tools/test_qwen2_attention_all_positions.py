import unittest
import torch
from bench_qwen2_attention_all_positions import predictions

class AllPositionTests(unittest.TestCase):
    def test_earlier_tokens_contribute_to_full_predictor(self):
        clean=torch.zeros(2,2,2);patched=torch.tensor([[[1.,2.],[3.,4.]],[[1.,2.],[3.,4.]]])
        gradient=torch.tensor([[[1.,0.],[0.,2.]],[[1.,0.],[0.,2.]]])
        lens=torch.tensor([[0.,1.],[1.,0.]])
        full,last,direct=predictions(clean,patched,gradient,lens)
        self.assertEqual(float(full),18.)
        self.assertEqual(float(last),9.)
        self.assertEqual(float(direct),5.)

if __name__=='__main__':unittest.main()
