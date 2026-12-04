"""Execute the decoder layers before a recurrent edit once per shared cue."""

from contextlib import ExitStack
from copy import copy

import torch
from transformers.cache_utils import DynamicLayer, LinearAttentionLayer

from qwen35_segmented_attention import (
    SegmentedAttentionLayer,
    fork_segmented_qwen35_cache,
    segmented_attention,
)
from qwen35_warm_chunk import retained_linear_states


class SharedTrunkReplay:
    """Candidate cache for unmasked text replay with one edited layer."""

    def __init__(self, model, prefix, *, edit_layer, edit_head, edit):
        self.model = model
        self.blocks = model.model.language_model.layers
        self.width = edit.shape[0]
        if not 0 <= edit_layer < len(self.blocks) or len(prefix.layers) != len(self.blocks):
            raise ValueError("Expected an edited layer in the supplied model's cache.")
        # The normal fork validates and prepares layers at or after the edit.
        # Earlier layers need only one copy until their input tokens differ.
        suffix = copy(prefix)
        suffix.layers = prefix.layers[edit_layer:]
        self.cache = fork_segmented_qwen35_cache(suffix, edit_layer=0, edit_head=edit_head, edit=edit)
        self.cache.layers[:0] = [self._single(layer) for layer in prefix.layers[:edit_layer]]
        self.shared_layers = edit_layer
        self.linear = [(i, layer.linear_attn) for i, layer in enumerate(self.blocks)
                       if hasattr(layer, "linear_attn")]

    @staticmethod
    def _single(layer):
        if type(layer) is DynamicLayer and layer.is_initialized and layer.keys.shape[0] == 1:
            return SegmentedAttentionLayer(layer, 1)
        if (type(layer) is LinearAttentionLayer and layer.is_conv_states_initialized
                and layer.is_recurrent_states_initialized and layer.recurrent_states.shape[0] == 1):
            branch = copy(layer)
            branch.conv_states = layer.conv_states.clone()
            branch.recurrent_states = layer.recurrent_states.clone()
            return branch
        raise ValueError("Sharing requires an initialized single-row text history.")

    def _materialize(self):
        for layer in self.cache.layers[:self.shared_layers]:
            names = ("keys", "values") if isinstance(layer, SegmentedAttentionLayer) else (
                "conv_states", "recurrent_states")
            for name in names:
                value = getattr(layer, name)
                setattr(layer, name, value.expand(self.width, *value.shape[1:]).clone())
            if isinstance(layer, LinearAttentionLayer):
                layer.max_batch_size = self.width
        self.shared_layers = 0

    def step(self, tokens):
        """Advance an equal-length batch, expanding private state on divergence."""
        if tokens.ndim != 2 or tokens.shape[0] != self.width or tokens.shape[1] == 0:
            raise ValueError("Expected a nonempty token sequence for every candidate.")
        share = self.shared_layers > 0
        if share and not torch.equal(tokens, tokens[:1].expand_as(tokens)):
            self._materialize()
            share = False
        with ExitStack() as scope:
            scope.enter_context(segmented_attention(self.model, self.cache))
            if tokens.shape[1] > 1:
                scope.enter_context(retained_linear_states(self.linear, self.cache, block=False))
            if share:
                def expand_hidden(layer, inputs, hidden):
                    return hidden.expand(self.width, *hidden.shape[1:])

                boundary = self.blocks[self.shared_layers - 1]
                hook = boundary.register_forward_hook(expand_hidden)
                scope.callback(hook.remove)
            out = self.model(input_ids=tokens[:1] if share else tokens, past_key_values=self.cache,
                             use_cache=True, logits_to_keep=1)
        return out.logits[:, -1]
