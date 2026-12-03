import unittest
from bench_qwen2_context_guarded_edits import pick

class GuardedPickTests(unittest.TestCase):
    def test_guard_rejection_and_abstention(self):
        rows=[{'margin_gain':.1,'target_tv':.02,'guards_preserved':False},
              {'margin_gain':.02,'target_tv':.03,'guards_preserved':True}]
        self.assertEqual(pick(rows,False),0)
        self.assertEqual(pick(rows,True),1)
        self.assertIsNone(pick(rows[:1],True))

if __name__=='__main__':unittest.main()
