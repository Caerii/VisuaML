"""CPU checks for the cache write used by the native Qwen experiment."""

from types import SimpleNamespace
import unittest

import torch

from qwen_attention_code_edit import Site, candidate_grid, edit_cost, edited_cache, generate_batch


class AttentionEditTest(unittest.TestCase):
    def test_value_edit_leaves_other_rows_heads_tokens_and_keys_intact(self):
        base = SimpleNamespace(layers=[SimpleNamespace(keys=torch.zeros(1, 2, 4, 3),
                                                        values=torch.zeros(1, 2, 4, 3))])
        donor = SimpleNamespace(layers=[SimpleNamespace(keys=torch.ones(1, 2, 4, 3),
                                                         values=torch.ones(1, 2, 4, 3))])

        def repeat(cache, count):
            return SimpleNamespace(layers=[SimpleNamespace(**{
                name: value.repeat_interleave(count, dim=0) for name, value in vars(cache.layers[0]).items()
            })])

        spans = {"first": slice(1, 2), "length": 4}
        value = Site(0, 1, "first", ("values",))
        output = edited_cache(SimpleNamespace(repeat_cache=repeat), base, donor, [(), (value,)], spans)
        expected = torch.zeros(2, 2, 4, 3)
        expected[1, 1, 1] = 1
        torch.testing.assert_close(output.layers[0].values, expected)
        torch.testing.assert_close(output.layers[0].keys, torch.zeros_like(expected))
        torch.testing.assert_close(base.layers[0].values, torch.zeros(1, 2, 4, 3))
        self.assertEqual(edit_cost((value,), spans, 3), 3)

    def test_single_head_grid_includes_every_position_and_field_mode(self):
        site = Site(3, 0)
        edits = candidate_grid((site,), (site,))
        self.assertEqual(len(edits), 10)
        self.assertTrue(all((Site(3, 0, position, (field,)),) in edits
                            for position in ("first", "second", "code") for field in ("keys", "values")))

    def test_greedy_generation_uses_argmax_on_a_tie(self):
        exp = SimpleNamespace(replay=lambda suffix, cache, size: SimpleNamespace(logits=torch.zeros(1, 1, 8)))
        self.assertEqual(generate_batch(exp, [0], None, [7], 1),
                         [{"tokens": [0], "exact": False, "first_margin": 0.0}])


if __name__ == "__main__":
    unittest.main()
