import unittest
from bench_qwen2_attention_position_causality import decompose

class DecompositionTests(unittest.TestCase):
    def test_interaction_is_remainder_of_causal_arms(self):
        self.assertAlmostEqual(decompose(1.2,.5,.4),.3)

if __name__=='__main__':unittest.main()
