import unittest
from bench_qwen2_guard_distribution_edits import pick

class GuardSelectionTests(unittest.TestCase):
    def test_uses_target_and_separate_guard_distributions(self):
        rows=[{'target_correct':True,'guards_preserved':True,'guard_tvs':[.06,.01]},
              {'target_correct':True,'guards_preserved':True,'guard_tvs':[.03,.02]}]
        self.assertEqual(pick(rows,False),0)
        self.assertEqual(pick(rows,True),1)
        self.assertIsNone(pick(rows[:1],True))

if __name__=='__main__':unittest.main()
