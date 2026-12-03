import unittest

import torch
from transformers.cache_utils import DynamicCache, DynamicLayer, LinearAttentionLayer

from qwen35_cache_fork import fork_qwen35_cache


def prefix_cache():
    cache = DynamicCache()
    cache.layers = [DynamicLayer(), LinearAttentionLayer(), LinearAttentionLayer()]
    kv = torch.arange(24, dtype=torch.float32).reshape(1, 2, 3, 4)
    cache.layers[0].update(kv, -kv)
    for layer in cache.layers[1:]:
        layer.update_conv_state(torch.ones(1, 4, 3))
        layer.update_recurrent_state(torch.ones(1, 2, 4, 4))
    return cache


class CacheForkTests(unittest.TestCase):
    def test_borrowed_buffers_are_replaced_and_edits_do_not_leak(self):
        base = prefix_cache()
        edit = torch.ones(1, 4, 4)
        a = fork_qwen35_cache(base, edit_layer=1, edit_head=0, edit=edit)
        b = fork_qwen35_cache(base, edit_layer=1, edit_head=0, edit=-edit)
        self.assertIs(a.layers[0].keys, base.layers[0].keys)
        self.assertIs(a.layers[2].recurrent_states, base.layers[2].recurrent_states)
        self.assertIsNot(a.layers[2].conv_states, base.layers[2].conv_states)
        self.assertIsNot(a.layers[1].recurrent_states, b.layers[1].recurrent_states)
        torch.testing.assert_close(a.layers[1].recurrent_states[:, 0], 2 * edit)
        torch.testing.assert_close(b.layers[1].recurrent_states[:, 0], 0 * edit)
        new = torch.full((1, 2, 1, 4), 42.)
        a.layers[0].update(new, new)
        a.layers[2].update_conv_state(torch.full((1, 4, 1), 42.))
        a.layers[2].update_recurrent_state(torch.full((1, 2, 4, 4), 42.))
        self.assertEqual(base.layers[0].keys.shape[-2], 3)
        self.assertEqual(a.layers[0].keys.shape[-2], 4)
        torch.testing.assert_close(base.layers[2].conv_states, torch.ones(1, 4, 3))
        torch.testing.assert_close(b.layers[2].recurrent_states, torch.ones(1, 2, 4, 4))

    def test_reset_does_not_zero_a_borrowed_prefix(self):
        base = prefix_cache()
        fork = fork_qwen35_cache(base, edit_layer=1, edit_head=1, edit=torch.ones(1, 4, 4))
        fork.reset()
        self.assertGreater(int(base.layers[0].keys.count_nonzero()), 0)
        self.assertTrue(bool(base.layers[2].recurrent_states.all()))
        self.assertEqual(int(fork.layers[0].keys.count_nonzero()), 0)
        self.assertEqual(int(fork.layers[2].recurrent_states.count_nonzero()), 0)

    def test_attention_only_sharing_copies_all_recurrent_states(self):
        base = prefix_cache()
        with self.assertRaisesRegex(ValueError, "finite edit"):
            fork_qwen35_cache(base, edit_layer=1, edit_head=0, edit=torch.ones(1, 4, 3))
        fork = fork_qwen35_cache(base, edit_layer=1, edit_head=0,
                                 edit=torch.zeros(1, 4, 4), share_recurrence=False)
        self.assertIs(fork.layers[0].keys, base.layers[0].keys)
        self.assertIsNot(fork.layers[2].recurrent_states, base.layers[2].recurrent_states)
        torch.testing.assert_close(fork.layers[2].recurrent_states, base.layers[2].recurrent_states)
