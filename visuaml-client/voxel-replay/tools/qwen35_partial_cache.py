"""Experimental in-process partial prefill for unpadded Qwen3.5 text.

Tensor version checks detect ordinary in-place updates, not arbitrary storage
mutation, configuration changes, or untrusted callers. This is not a safety or
provenance boundary and is tied to the Transformers 5.5.4 implementation.
"""
from copy import deepcopy

import torch
import transformers
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_causal_mask


class PartialPrefill:
    def __init__(self, model, boundary, activation, cache, versions):
        self._model = model
        self.boundary = boundary
        self._activation = activation
        self._cache = cache
        self._versions = versions

    @property
    def activation_bytes(self):
        return self._activation.numel() * self._activation.element_size()

    def _signature(self):
        text = self._model.model.language_model
        params = list(text.embed_tokens.parameters())
        for layer in text.layers[:self.boundary]:
            params.extend(layer.parameters())
        return tuple((id(p), p._version) for p in params)

    @classmethod
    @torch.no_grad()
    def capture(cls, model, ids, boundary):
        if transformers.__version__ != '5.5.4' or model.config.model_type != 'qwen3_5':
            raise ValueError('requires Qwen3.5 and Transformers 5.5.4')
        if model.training or ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] == 0:
            raise ValueError('requires eval mode and one nonempty unpadded text sequence')
        text = model.model.language_model
        if text.config.pad_token_id is not None and bool((ids == text.config.pad_token_id).any()):
            raise ValueError('padding tokens are not supported')
        if not isinstance(boundary, int) or isinstance(boundary, bool) or not 0 <= boundary < len(text.layers):
            raise ValueError('invalid boundary')
        values = []
        hook = text.layers[boundary].register_forward_pre_hook(lambda _m, args: values.append(args[0].detach().clone()))
        try:
            cache = model(input_ids=ids, use_cache=True, logits_to_keep=1).past_key_values
        finally:
            hook.remove()
        if len(values) != 1:
            raise RuntimeError('boundary did not execute exactly once')
        snapshot = cls(model, boundary, values[0], cache, None)
        snapshot._versions = snapshot._signature()
        return snapshot

    @torch.no_grad()
    def rebuild(self):
        if self._model.training or self._signature() != self._versions:
            raise RuntimeError('upstream parameters or evaluation mode changed; recapture required')
        text = self._model.model.language_model
        activation = self._activation
        length = activation.shape[1]
        cache = DynamicCache(config=text.config)
        positions = torch.arange(length, device=activation.device).view(1, 1, -1).expand(4, 1, -1)
        causal = create_causal_mask(config=text.config, inputs_embeds=activation, attention_mask=None,
                                    past_key_values=cache, position_ids=positions[0])
        embeddings = text.rotary_emb(activation, positions[1:])
        hidden = activation
        for i in range(self.boundary, len(text.layers)):
            mask = None if text.config.layer_types[i] == 'linear_attention' else causal
            hidden = text.layers[i](hidden, position_embeddings=embeddings, attention_mask=mask,
                                    position_ids=positions[0], past_key_values=cache, use_cache=True)
        for i in range(self.boundary):
            cache.layers[i] = deepcopy(self._cache.layers[i])
        return cache
