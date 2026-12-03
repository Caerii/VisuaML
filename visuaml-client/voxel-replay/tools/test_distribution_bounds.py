import unittest
import torch
from visuaml.fast_weights.distribution_bounds import winner_tv_bracket

class WinnerTVTests(unittest.TestCase):
    def test_two_way_tie_and_multicompetitor(self):
        a,b=winner_tv_bracket(torch.tensor([.6,.4],dtype=torch.float64),1)
        self.assertAlmostEqual(float((a+b)/2),.1,places=12)
        a,b=winner_tv_bracket(torch.tensor([.4,.35,.25],dtype=torch.float64),2)
        self.assertAlmostEqual(float((a+b)/2),1/12,places=12)
        self.assertGreater(float(a),(.4-.25)/2)

    def test_already_winner_and_invalid(self):
        p=torch.tensor([.6,.4],dtype=torch.float64)
        a,b=winner_tv_bracket(p,0)
        self.assertEqual(float(a),0.)
        self.assertEqual(float(b),0.)
        with self.assertRaises(ValueError):winner_tv_bracket(torch.tensor([.3,.4]),1)
        with self.assertRaises(ValueError):winner_tv_bracket(p,2)

if __name__=='__main__':unittest.main()
