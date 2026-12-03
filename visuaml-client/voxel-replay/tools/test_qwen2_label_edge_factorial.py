import unittest
from bench_qwen2_label_edge_factorial import shapley

class FactorialTests(unittest.TestCase):
    def test_additive_and_three_way_interaction(self):
        v={i:sum((j+1) for j in range(3) if i&(1<<j)) for i in range(8)}
        self.assertEqual(shapley(v,3),[1.,2.,3.])
        v={i:float(i==7) for i in range(8)}
        for a in shapley(v,3):self.assertAlmostEqual(a,1/3)
        with self.assertRaises(ValueError):shapley({0:0.},3)

if __name__=='__main__':unittest.main()
