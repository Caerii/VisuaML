import unittest
from types import SimpleNamespace

import torch
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

from qwen35_segmented_attention import (
    SegmentedAttentionLayer,
    fork_segmented_qwen35_cache,
    segmented_attention,
    shared_prefix_attention,
)
from test_qwen35_cache_fork import prefix_cache


class SegmentedAttentionTests(unittest.TestCase):
    def test_grouped_attention_matches_concatenation_with_causal_and_padding_masks(self):
        rng = torch.Generator().manual_seed(31065)
        query = torch.randn(3, 6, 3, 4, generator=rng)
        p_key, p_value = (torch.randn(1, 2, 17, 4, generator=rng) for _ in range(2))
        t_key, t_value = (torch.randn(3, 2, 5, 4, generator=rng) for _ in range(2))
        keys = torch.cat((p_key.expand(3, -1, -1, -1), t_key), dim=2).repeat_interleave(3, dim=1)
        values = torch.cat((p_value.expand(3, -1, -1, -1), t_value), dim=2).repeat_interleave(3, dim=1)
        causal = torch.arange(22) <= torch.arange(19, 22)[:, None]
        masked = causal[None, None].expand(3, -1, -1, -1).clone()
        masked[0, :, 0, :17] = False
        masked[1, :, 1, 17:] = False
        for mask in (None, masked, torch.zeros_like(masked, dtype=torch.float32).masked_fill(~masked, -torch.inf)):
            logits = (query @ keys.transpose(-1, -2)) * .5
            if mask is None:
                logits = logits.masked_fill(~causal, -torch.inf)
            elif mask.dtype == torch.bool:
                logits = logits.masked_fill(~mask, -torch.inf)
            else:
                logits = logits + mask
            expected = (logits.softmax(-1) @ values).transpose(1, 2)
            actual = shared_prefix_attention(query, p_key, p_value, t_key, t_value, scaling=.5, attention_mask=mask)
            torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-5)

    def test_logical_length_includes_prefix_without_allocating_batch_copies(self):
        base = prefix_cache()
        cache = fork_segmented_qwen35_cache(base, edit_layer=1, edit_head=0, edit=torch.zeros(3, 4, 4))
        branch = cache.layers[0]
        self.assertIsInstance(branch, SegmentedAttentionLayer)
        self.assertIs(branch.prefix_key, base.layers[0].keys)
        self.assertEqual(branch.keys.shape, (3, 2, 0, 4))
        self.assertEqual(cache.get_seq_length(), 3)
        token = torch.zeros(3, 2, 1, 4)
        with self.assertRaisesRegex(ValueError, "attention scope"):
            branch.update(token, token)
        branch.active = True
        branch.update(token, token)
        self.assertEqual(cache.get_seq_length(), 4)
        self.assertEqual(branch.keys.shape, (3, 2, 1, 4))
        self.assertEqual(base.get_seq_length(), 3)

    @torch.no_grad()
    def test_dispatch_handles_the_matched_layer_and_restores_on_error(self):
        base = prefix_cache()
        cache = fork_segmented_qwen35_cache(base, edit_layer=1, edit_head=0, edit=torch.zeros(3, 4, 4))
        module = torch.nn.Identity()
        blocks = SimpleNamespace(layers=[SimpleNamespace(self_attn=module)])
        model = SimpleNamespace(model=SimpleNamespace(language_model=blocks), training=False)
        dispatch = qwen.ALL_ATTENTION_FUNCTIONS
        original = dispatch.get_interface
        query = torch.zeros(3, 2, 1, 4)

        with self.assertRaisesRegex(RuntimeError, "exercise cleanup"), segmented_attention(model, cache):
            key, value = cache.layers[0].update(query, query)
            reader = dispatch.get_interface("eager", qwen.eager_attention_forward)
            output, weights = reader(module, query, key, value, None, scaling=.5, dropout=0.)
            self.assertEqual(output.shape, (3, 1, 2, 4))
            self.assertIsNone(weights)
            raise RuntimeError("exercise cleanup")
        self.assertEqual(dispatch.get_interface, original)
        self.assertFalse(cache.layers[0].active)
