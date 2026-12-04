"""Keep one copy of pre-edit decoder state per distinct token history."""

from contextlib import ExitStack

import torch
from transformers.cache_utils import LinearAttentionLayer

from qwen35_segmented_attention import SegmentedAttentionLayer, segmented_attention
from qwen35_shared_trunk import SharedTrunkReplay
from qwen35_warm_chunk import retained_linear_states


def refine_histories(histories, tokens):
    """Return candidate-to-group indices, parent groups and representative rows."""
    lookup = {}
    indices, parents, representatives = [], [], []
    for candidate, (parent, cue) in enumerate(zip(histories, tokens.tolist(), strict=True)):
        key = parent, tuple(cue)
        if key not in lookup:
            lookup[key] = len(parents)
            parents.append(parent)
            representatives.append(candidate)
        indices.append(lookup[key])
    return indices, parents, representatives


class GroupedTrunkReplay(SharedTrunkReplay):
    """Replay CPU text with one pre-edit cache row per causal history."""

    def __init__(self, model, prefix, *, edit_layer, edit_head, edit):
        if edit.device.type != "cpu":
            raise ValueError("Grouped trunk replay measures CPU text inference.")
        super().__init__(model, prefix, edit_layer=edit_layer, edit_head=edit_head, edit=edit)
        self.histories = [0] * self.width
        self.groups = 1 if edit_layer else self.width

    def _split(self, parents):
        indices = torch.tensor(parents, dtype=torch.long)
        for layer in self.cache.layers[:self.shared_layers]:
            names = ("keys", "values") if isinstance(layer, SegmentedAttentionLayer) else (
                "conv_states", "recurrent_states")
            for name in names:
                setattr(layer, name, getattr(layer, name).index_select(0, indices))
            if isinstance(layer, LinearAttentionLayer):
                layer.max_batch_size = len(parents)

    def step(self, tokens):
        """Advance one upstream row per history and all edited rows."""
        if (tokens.device.type != "cpu" or tokens.dtype != torch.long or tokens.ndim != 2
                or tokens.shape[0] != self.width or tokens.shape[1] == 0):
            raise ValueError("Expected nonempty CPU token IDs for every candidate.")
        if not self.shared_layers or self.groups == self.width:
            return super().step(tokens)
        if self.model.training or torch.is_grad_enabled():
            raise ValueError("Grouped replay requires inference mode.")
        indices, parents, representatives = refine_histories(self.histories, tokens)
        if len(parents) != self.groups:
            self._split(parents)
        self.groups = len(parents)
        self.histories = indices
        if self.groups == self.width:
            # First-occurrence order puts singleton rows in candidate order.
            self.shared_layers = 0
            return super().step(tokens)
        with ExitStack() as scope:
            scope.enter_context(segmented_attention(self.model, self.cache))
            if tokens.shape[1] > 1:
                scope.enter_context(retained_linear_states(self.linear, self.cache, block=False))
            boundary = self.blocks[self.shared_layers - 1]
            batch_indices = torch.tensor(indices, dtype=torch.long)

            def expand_hidden(layer, inputs, hidden):
                if self.groups == 1:
                    return hidden.expand(self.width, *hidden.shape[1:])
                return hidden.index_select(0, batch_indices)

            hook = boundary.register_forward_hook(expand_hidden)
            scope.callback(hook.remove)
            if self.groups > 1:
                # This adapter supplies automatic, unmasked text positions.
                # Every row uses the same positions and causal mask, which
                # can broadcast from one row after the hidden-state fanout.
                def broadcast_positions(layer, inputs, kwargs):
                    kwargs["position_embeddings"] = tuple(x[:1] for x in kwargs["position_embeddings"])
                    if kwargs["attention_mask"] is not None:
                        kwargs["attention_mask"] = kwargs["attention_mask"][:1]
                    return inputs, kwargs

                for block in self.blocks[self.shared_layers:]:
                    if hasattr(block, "self_attn"):
                        hook = block.register_forward_pre_hook(broadcast_positions, with_kwargs=True)
                        scope.callback(hook.remove)
            out = self.model(input_ids=tokens[representatives], past_key_values=self.cache,
                             use_cache=True, logits_to_keep=1)
        return out.logits[:, -1]
