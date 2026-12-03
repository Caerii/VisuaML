"""Experimental streaming extension for retained Qwen3.5 boundary activations.

Uses version counters, which do not detect all mutations. No concurrent writes,
padded batches, multimodal inputs, external cache mutation, or training mode.
"""
from copy import deepcopy

import torch

from qwen35_partial_cache import PartialPrefill


class StreamingPartialPrefill:
    def __init__(self, snapshot):
        self._snapshot = snapshot
        self._model = snapshot._model
        self._cache = deepcopy(snapshot._cache)
        self._versions = self._signature()

    @classmethod
    def capture(cls, model, ids, boundary):
        return cls(PartialPrefill.capture(model, ids, boundary))

    def _signature(self):
        return tuple((id(p), p._version) for p in self._model.parameters())

    @property
    def token_count(self):
        return self._snapshot._activation.shape[1]

    @property
    def activation_bytes(self):
        return self._snapshot.activation_bytes

    @torch.no_grad()
    def advance(self, token):
        if self._model.training or self._signature() != self._versions:
            raise RuntimeError('model changed; refresh or recapture required')
        if token.ndim != 2 or token.shape != (1, 1) or token.dtype != torch.long:
            raise ValueError('expected one integer token')
        pad = self._model.model.language_model.config.pad_token_id
        if pad is not None and int(token.item()) == pad:
            raise ValueError('padding tokens are not supported')
        observed = []
        layer = self._model.model.language_model.layers[self._snapshot.boundary]
        hook = layer.register_forward_pre_hook(lambda _m, args: observed.append(args[0].detach().clone()))
        try:
            out = self._model(input_ids=token, past_key_values=deepcopy(self._cache), use_cache=True, logits_to_keep=1)
        finally:
            hook.remove()
        if len(observed) != 1 or observed[0].shape[1] != 1:
            raise RuntimeError('boundary did not execute once for one token')
        self._cache = out.past_key_values
        self._snapshot._cache = self._cache
        self._snapshot._activation = torch.cat((self._snapshot._activation, observed[0]), dim=1)
        return out.logits.detach()

    @torch.no_grad()
    def refresh(self):
        # The underlying partial snapshot rejects ordinary upstream mutations.
        self._cache = self._snapshot.rebuild()
        self._snapshot._cache = self._cache
        self._versions = self._signature()

    def cache_copy(self):
        if self._model.training or self._signature() != self._versions:
            raise RuntimeError('model changed; refresh or recapture required')
        return deepcopy(self._cache)
