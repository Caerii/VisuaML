"""Eager Qwen3.5 attention with one shared prefix and private branch tails."""

from contextlib import contextmanager
from unittest.mock import patch

import torch
from transformers.cache_utils import DynamicLayer
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

from qwen35_cache_fork import fork_qwen35_cache


class SegmentedAttentionLayer(DynamicLayer):
    """Logical prefix and tail cache. The scoped interface consumes the tail."""

    def __init__(self, prefix, batch):
        super().__init__()
        self.prefix_key, self.prefix_value = prefix.keys, prefix.values
        self.keys = prefix.keys.new_empty((batch, prefix.keys.shape[1], 0, prefix.keys.shape[-1]))
        self.values = prefix.values.new_empty((batch, prefix.values.shape[1], 0, prefix.values.shape[-1]))
        self.dtype, self.device = prefix.keys.dtype, prefix.keys.device
        self.is_initialized = True
        self.active = False

    def get_seq_length(self):
        return self.prefix_key.shape[-2] + self.keys.shape[-2]

    def update(self, key_states, value_states, *args, **kwargs):
        if not self.active:
            raise ValueError("A segmented cache requires the shared-prefix attention scope.")
        return super().update(key_states, value_states, *args, **kwargs)


def fork_segmented_qwen35_cache(cache, *, edit_layer, edit_head, edit):
    """Create a branch batch with private recurrence and a single stored prefix."""
    if any(type(layer) is DynamicLayer and
           (layer.keys is None or layer.keys.shape[0] != 1 or layer.keys.shape[-2] == 0)
           for layer in cache.layers):
        raise ValueError("Shared-prefix attention requires one nonempty attention history.")
    fork = fork_qwen35_cache(cache, edit_layer=edit_layer, edit_head=edit_head, edit=edit)
    for i, layer in enumerate(cache.layers):
        if type(layer) is DynamicLayer:
            fork.layers[i] = SegmentedAttentionLayer(layer, edit.shape[0])
    return fork


def _mask_scores(scores, mask):
    if mask.dtype == torch.bool:
        return scores.masked_fill(~mask, -torch.inf)
    return scores + mask


def _shifted_weights(scores):
    peak = scores.amax(dim=-1, keepdim=True)
    shift = peak.masked_fill(torch.isneginf(peak), 0.)
    return peak, (scores - shift).exp()


def shared_prefix_attention(query, prefix_key, prefix_value, tail_key, tail_value, *, scaling, attention_mask=None):
    """Attend exactly over the union of the prefix and causal tail in real arithmetic.

    The shared prefix has batch size one. The query and tails are batched,
    have already had positions applied, and use grouped query heads.
    """
    batch, heads, q_len, dim = query.shape
    _, kv_heads, prefix_len, _ = prefix_key.shape
    tail_len = tail_key.shape[-2]
    if prefix_key.shape[0] != 1 or heads % kv_heads or prefix_len < 1 or not 1 <= q_len <= tail_len:
        raise ValueError("Expected a common nonempty prefix and an appended causal query.")
    groups = heads // kv_heads
    q = query.reshape(batch, kv_heads, groups, q_len, dim)
    packed = q.permute(1, 0, 2, 3, 4).reshape(kv_heads, batch * groups * q_len, dim)
    prefix_scores = (packed @ prefix_key[0].transpose(-1, -2) * scaling)
    prefix_scores = prefix_scores.reshape(kv_heads, batch, groups, q_len, prefix_len).permute(1, 0, 2, 3, 4)
    tail_scores = q.flatten(2, 3) @ tail_key.transpose(-1, -2) * scaling
    tail_scores = tail_scores.reshape(batch, kv_heads, groups, q_len, tail_len)
    ends = torch.arange(tail_len - q_len, tail_len, device=query.device)
    allowed = torch.arange(tail_len, device=query.device)[None, :] <= ends[:, None]
    tail_scores = tail_scores.masked_fill(~allowed, -torch.inf)
    if attention_mask is not None:
        if attention_mask.ndim != 4 or attention_mask.shape[1] != 1 or attention_mask.shape[-1] != prefix_len + tail_len:
            raise ValueError("Expected a broadcastable logical attention mask.")
        mask = attention_mask.unsqueeze(1)
        prefix_scores = _mask_scores(prefix_scores, mask[..., :prefix_len])
        tail_scores = _mask_scores(tail_scores, mask[..., prefix_len:]).masked_fill(~allowed, -torch.inf)
    p_max, p_weights = _shifted_weights(prefix_scores)
    t_max, t_weights = _shifted_weights(tail_scores)
    common = torch.maximum(p_max, t_max)
    common = common.masked_fill(torch.isneginf(common), 0.)
    p_scale, t_scale = (p_max - common).exp(), (t_max - common).exp()
    p_sum, t_sum = p_weights.sum(-1, keepdim=True), t_weights.sum(-1, keepdim=True)
    p_packed = p_weights.permute(1, 0, 2, 3, 4).reshape(kv_heads, batch * groups * q_len, prefix_len)
    p_numerator = (p_packed @ prefix_value[0]).reshape(kv_heads, batch, groups, q_len, dim).permute(1, 0, 2, 3, 4)
    t_numerator = (t_weights.flatten(2, 3) @ tail_value).reshape(batch, kv_heads, groups, q_len, dim)
    mass = p_sum * p_scale + t_sum * t_scale
    result = (p_numerator * p_scale + t_numerator * t_scale) / mass.clamp_min(torch.finfo(mass.dtype).tiny)
    return result.reshape(batch, heads, q_len, dim).transpose(1, 2).contiguous()


@contextmanager
def segmented_attention(model, cache):
    """Route scoped Qwen text attention through the segmented cache.

    This uses the pinned eager interface in an exclusive model execution.
    """
    layers = model.model.language_model.layers
    matched = {layers[i].self_attn: layer for i, layer in enumerate(cache.layers)
               if type(layer) is SegmentedAttentionLayer}
    if (not matched or model.training or torch.is_grad_enabled()
            or any(layer.active or layer.dtype != torch.float32 for layer in matched.values())):
        raise ValueError("Expected an inactive FP32 segmented cache for inference.")
    dispatch = qwen.ALL_ATTENTION_FUNCTIONS
    stock_interface = dispatch.get_interface

    def get_interface(implementation, default):
        original = stock_interface(implementation, default)

        def attention(module, query, key, value, attention_mask, *, scaling, dropout, **kwargs):
            layer = matched.get(module)
            if layer is None:
                return original(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kwargs)
            if dropout:
                raise ValueError("Segmented attention requires zero attention dropout.")
            return shared_prefix_attention(query, layer.prefix_key, layer.prefix_value, key, value,
                                           scaling=scaling, attention_mask=attention_mask), None

        return attention

    with patch.object(dispatch, "get_interface", get_interface):
        for layer in matched.values():
            layer.active = True
        try:
            yield
        finally:
            for layer in matched.values():
                layer.active = False
