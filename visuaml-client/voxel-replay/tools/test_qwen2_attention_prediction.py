import unittest
import torch
from bench_qwen2_attention_prediction import predictions

class PredictionTests(unittest.TestCase):
    def test_predictors_account_for_all_changed_heads(self):
        clean=torch.zeros(2,2);patched=torch.tensor([[1.,2.],[3.,4.]])
        gradient=torch.tensor([[1.,0.],[0.,2.]])
        lens=torch.tensor([[0.,1.],[1.,0.]])
        a,b=predictions(clean,patched,gradient,lens)
        self.assertEqual(float(a),9.)
        self.assertEqual(float(b),5.)

if __name__=='__main__':unittest.main()
