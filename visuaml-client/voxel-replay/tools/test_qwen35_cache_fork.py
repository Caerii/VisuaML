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

    def test_multiple_edits_broadcast_borrowed_states_and_copy_writable_rows(self):
        base = prefix_cache()
        edit = torch.stack((torch.ones(4, 4), -torch.ones(4, 4)))
        branched = fork_qwen35_cache(base, edit_layer=1, edit_head=0, edit=edit)
        self.assertEqual(branched.layers[0].keys.stride(0), 0)
        self.assertEqual(branched.layers[2].recurrent_states.stride(0), 0)
        self.assertEqual(branched.layers[2].max_batch_size, 2)
        torch.testing.assert_close(branched.layers[1].recurrent_states[:, 0], 1 + edit)
        branched.layers[2].conv_states[0].zero_()
        new_kv = torch.zeros(2, 2, 1, 4)
        branched.layers[0].update(new_kv, new_kv)
        torch.testing.assert_close(branched.layers[2].conv_states[1], base.layers[2].conv_states[0])
        self.assertEqual(base.layers[0].keys.shape, (1, 2, 3, 4))

    def test_mismatched_batch_is_rejected_for_an_already_batched_prefix(self):
        base = prefix_cache()
        for layer in base.layers:
            for name in ("keys", "values", "conv_states", "recurrent_states"):
                if hasattr(layer, name):
                    setattr(layer, name, getattr(layer, name).repeat_interleave(2, dim=0))
        nested = fork_qwen35_cache(base, edit_layer=1, edit_head=0, edit=torch.zeros(2, 4, 4))
        torch.testing.assert_close(nested.layers[1].recurrent_states, base.layers[1].recurrent_states)
        with self.assertRaisesRegex(ValueError, "finite edit"):
            fork_qwen35_cache(base, edit_layer=1, edit_head=0, edit=torch.zeros(3, 4, 4))
