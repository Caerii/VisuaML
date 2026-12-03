"""Regression checks for repeated-record history accounting."""

import unittest

import torch

from bench_stronger_edit_gate import older_failures


class HistoryAccountingTests(unittest.TestCase):
    def test_revisited_slot_excludes_itself_and_includes_higher_slots(self):
        correct = torch.tensor([[True, True, False, True],
                                [False, True, True, True],
                                [True, False, True, True]])
        self.assertEqual(older_failures(correct, {0, 1, 2}, 0), 2)
        self.assertEqual(older_failures(correct, {0, 1, 2}, 2), 2)
        self.assertEqual(older_failures(correct, set(), 0), 0)


if __name__ == "__main__":
    unittest.main()
