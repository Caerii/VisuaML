"""Carry initialized Qwen3.5 linear-attention states through a cached chunk."""

from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import transformers
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5GatedDeltaNet,
    torch_causal_conv1d_update,
    torch_chunk_gated_delta_rule,
    torch_recurrent_gated_delta_rule,
)


def warm_convolution(state):
    # The stock chunk branch writes its cold tail before invoking the
    # convolution. Save the incoming tail before it can be overwritten.
    tail = state.clone()

    def convolve(x, weight, bias, activation, seq_idx):
        if seq_idx is not None:
            raise ValueError("Warm convolution requires an unsegmented cue.")
        result = torch_causal_conv1d_update(x, tail, weight, bias, activation)
        state.copy_(tail)
        return result

    return convolve


def warm_delta(state, block):
    def compute(query, key, value, **kwargs):
        kwargs["initial_state"] = state
        if block:
            return torch_chunk_gated_delta_rule(query, key, value,
                                               chunk_size=min(query.shape[1], 64), **kwargs)
        return torch_recurrent_gated_delta_rule(query, key, value, **kwargs)

    return compute


@contextmanager
def retained_linear_states(layers, cache, *, convolution=True, recurrence=True, block=True):
    """Supply saved states to the stock projections and cache update.

    The scoped kernel overrides target the cold multi-token branch of
    Transformers 5.5.4. Callers use an unmasked text cue and exclusive
    access to the model throughout the forward.
    """
    if transformers.__version__ != "5.5.4":
        raise ValueError("The warm chunk adapter targets Transformers 5.5.4.")
    with ExitStack() as scope:
        for index, layer in layers:
            if not isinstance(layer, Qwen3_5GatedDeltaNet) or not cache.has_previous_state(index):
                raise ValueError("Warm chunk replay needs initialized Qwen3.5 linear-attention layers.")
            state = cache.layers[index]
            if convolution:
                scope.enter_context(patch.object(layer, "causal_conv1d_fn", warm_convolution(state.conv_states)))
            if recurrence:
                scope.enter_context(patch.object(
                    layer, "chunk_gated_delta_rule", warm_delta(state.recurrent_states, block)
                ))
        yield


def replay_warm(exp, cue, cache, *, convolution=True, recurrence=True, block=True):
    if not cue:
        raise ValueError("A recall cue must contain at least one token.")
    if len(cue) == 1:
        return exp.step([cue], cache)
    layers = [(index, exp.layers[index].linear_attn) for index in exp.recurrent]
    with retained_linear_states(layers, cache, convolution=convolution, recurrence=recurrence, block=block):
        return exp.step([cue], cache)
