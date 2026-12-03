from copy import deepcopy
import unittest

import torch
from transformers.cache_utils import DynamicCache
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet

from qwen35_warm_chunk import retained_linear_states


class WarmChunkTests(unittest.TestCase):
    @torch.inference_mode()
    def test_warm_chunk_and_next_token_match_native_recurrence(self):
        torch.manual_seed(17)
        config = Qwen3_5TextConfig(
            hidden_size=24, num_hidden_layers=1, layer_types=["linear_attention"], linear_conv_kernel_dim=4,
            linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=4, linear_value_head_dim=4,
        )
        layer = Qwen3_5GatedDeltaNet(config, 0).eval()
        prefix = torch.randn(2, 7, 24)
        initialized = DynamicCache(config=config)
        layer(prefix, cache_params=initialized)
        for length in (2, 9):
            inputs = torch.randn(2, length, 24)
            tail = torch.randn(2, 1, 24)
            serial = deepcopy(initialized)
            expected = torch.cat([layer(token, cache_params=serial) for token in inputs.split(1, dim=1)], dim=1)
            expected_tail = layer(tail, cache_params=serial)
            for block in (False, True):
                cached = deepcopy(initialized)
                with retained_linear_states([(0, layer)], cached, block=block):
                    actual = layer(inputs, cache_params=cached)
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-6)
                actual_tail = layer(tail, cache_params=cached)
                torch.testing.assert_close(actual_tail, expected_tail, rtol=1e-5, atol=2e-6)
                for name in ("conv_states", "recurrent_states"):
                    torch.testing.assert_close(getattr(cached.layers[0], name), getattr(serial.layers[0], name),
                                               rtol=1e-5, atol=2e-6)

    def test_scoped_kernels_restore_after_exception(self):
        with torch.inference_mode():
            config = Qwen3_5TextConfig(hidden_size=24, num_hidden_layers=1, layer_types=["linear_attention"],
                                      linear_num_key_heads=2, linear_num_value_heads=2,
                                      linear_key_head_dim=4, linear_value_head_dim=4)
            layer = Qwen3_5GatedDeltaNet(config, 0).eval()
            cache = DynamicCache(config=config)
            layer(torch.randn(1, 6, 24), cache_params=cache)
            original = layer.causal_conv1d_fn, layer.chunk_gated_delta_rule
            with self.assertRaisesRegex(RuntimeError, "synthetic failure"):
                with retained_linear_states([(0, layer)], cache):
                    raise RuntimeError("synthetic failure")
            self.assertEqual((layer.causal_conv1d_fn, layer.chunk_gated_delta_rule), original)
