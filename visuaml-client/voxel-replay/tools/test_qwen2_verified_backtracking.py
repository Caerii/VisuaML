import unittest
from bench_qwen2_verified_backtracking import choose

class BacktrackingTests(unittest.TestCase):
    def test_first_passing_candidate_and_abstention(self):
        samples=[{'margin_change':-.2,'tv':.06},{'margin_change':-.009,'tv':.01},
                 {'margin_change':-.02,'tv':.04},{'margin_change':-.03,'tv':.01}]
        self.assertEqual(choose(samples),2)
        self.assertIsNone(choose(samples[:2]))

if __name__=='__main__':unittest.main()
