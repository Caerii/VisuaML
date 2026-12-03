"""Fork the pinned eager Qwen3.5 dynamic cache for append-only replay."""

from copy import copy

import torch
import transformers
from transformers.cache_utils import DynamicCache, DynamicLayer, LinearAttentionLayer


class _BorrowedAttention(DynamicLayer):
    # DynamicLayer.update assigns fresh concatenations. Reset must also
    # replace storage because a fresh fork may still borrow its prefix.
    def reset(self):
        if self.is_initialized:
            self.keys = torch.zeros_like(self.keys)
            self.values = torch.zeros_like(self.values)


class _ReplaceRecurrence(LinearAttentionLayer):
    def update_recurrent_state(self, recurrent_states, **kwargs):
        # The eager gated-delta kernels return a newly evaluated state.
        # Rebinding it keeps the borrowed prefix unchanged.
        if not self.is_recurrent_states_initialized:
            self.lazy_initialization(recurrent_states=recurrent_states)
        self.recurrent_states = recurrent_states
        return self.recurrent_states

    def reset(self):
        if self.is_conv_states_initialized:
            self.conv_states.zero_()
        if self.is_recurrent_states_initialized:
            self.recurrent_states = torch.zeros_like(self.recurrent_states)
        self.has_previous_state = False


def _as_layer(layer, layer_type):
    result = layer_type.__new__(layer_type)
    result.__dict__.update(vars(layer))
    return result


def fork_qwen35_cache(cache, *, edit_layer, edit_head, edit, share_recurrence=True):
    """Fork an initialized, non-offloaded dynamic cache for eager Qwen3.5 append.

    Dynamic KV tensors are borrowed until append replaces them. The mutable
    convolution buffers and the edited recurrent layer are private. Other
    recurrent states can be borrowed until the model returns their new state.
    The input cache is an immutable prefix for the lifetime of its forks.
    """
    if transformers.__version__ != "5.5.4" or type(cache) is not DynamicCache or cache.offloading:
        raise ValueError("Expected the pinned, non-offloaded Qwen3.5 DynamicCache.")
    if not 0 <= edit_layer < len(cache.layers) or type(cache.layers[edit_layer]) is not LinearAttentionLayer:
        raise ValueError("The edit must select an existing linear-attention layer.")
    for layer in cache.layers:
        if type(layer) is DynamicLayer:
            ready = layer.is_initialized
        elif type(layer) is LinearAttentionLayer:
            ready = layer.is_conv_states_initialized and layer.is_recurrent_states_initialized
        else:
            raise ValueError("Unsupported cache layer type for selective forking.")
        if not ready:
            raise ValueError("All cache layers must be initialized before forking.")
    state = cache.layers[edit_layer].recurrent_states
    if (state.ndim != 4 or not 0 <= edit_head < state.shape[1]
            or edit.shape != state[:, edit_head].shape or edit.device != state.device
            or not torch.isfinite(edit).all()):
        raise ValueError("The finite edit must match the selected head's batch and state dimensions.")
    branch = copy(cache)
    branch.layers = []
    for i, layer in enumerate(cache.layers):
        if type(layer) is DynamicLayer:
            branch.layers.append(_as_layer(layer, _BorrowedAttention))
        else:
            fork = _as_layer(layer, _ReplaceRecurrence if share_recurrence else LinearAttentionLayer)
            fork.conv_states = layer.conv_states.clone()
            if i == edit_layer or not share_recurrence:
                fork.recurrent_states = layer.recurrent_states.clone()
            if i == edit_layer:
                fork.recurrent_states[:, edit_head].add_(edit)
            branch.layers.append(fork)
    return branch
