import unittest
from bench_qwen2_attention_gain_match import choose_bracket

class BracketTests(unittest.TestCase):
    def test_first_bracket_and_no_bracket(self):
        s=[(0.,{'margin_change':0.}),(.5,{'margin_change':-2.}),(1.,{'margin_change':0.})]
        self.assertEqual(choose_bracket(s,-1.)[0][0],0.)
        self.assertIsNone(choose_bracket(s,-3.))

if __name__=='__main__':unittest.main()
