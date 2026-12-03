from types import SimpleNamespace
import unittest

import numpy as np
import torch

from bench_qwen_crossed_answer import paired_alignment, token_margins


class CrossedAnswerTests(unittest.TestCase):
    def test_second_gap_uses_intended_prefix_even_when_first_token_loses(self):
        class Example:
            def repeat_cache(self, base, batch):
                return base

            def replay(self, cue, cache, batch):
                return SimpleNamespace(logits=torch.tensor([[[1., 5., 2.]], [[1., 0., 4.]]]),
                                       past_key_values=cache)

            def step(self, tokens, cache):
                self.fed = tokens
                return SimpleNamespace(logits=torch.tensor([[[4., 2., 0.]], [[0., 1., 2.]]]))

        exp = Example()
        margins = token_margins(exp, None, [9], [2, 0], 2)
        self.assertEqual(exp.fed, [[2], [2]])
        np.testing.assert_array_equal(margins, [[-3., 2.], [3., -2.]])

    def test_pair_allows_two_archive_changes_before_window_only(self):
        shared = {"prefixes": [[1, 2, 8, 6, 7], [1, 2, 8, 5, 7]], "window": slice(3, 5)}
        distinct = {"prefixes": [[3, 4, 8, 6, 7], [3, 4, 8, 5, 7]], "window": slice(3, 5)}
        self.assertTrue(paired_alignment((shared, distinct)))
        distinct["prefixes"][1][-1] = 0
        self.assertFalse(paired_alignment((shared, distinct)))
