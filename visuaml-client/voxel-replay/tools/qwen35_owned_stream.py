"""Experimental owned-cache streaming; a failed decode invalidates the object.

The caller must not share or mutate the cache, model, or snapshot concurrently.
Version-counter limitations from StreamingPartialPrefill still apply.
"""
import torch

from qwen35_streaming_partial import StreamingPartialPrefill


class OwnedStreamingPartialPrefill(StreamingPartialPrefill):
    def __init__(self, snapshot):
        super().__init__(snapshot)
        self._valid = True

    def _require_valid(self):
        if not self._valid:
            raise RuntimeError('cache invalidated by failed decode; recapture required')

    def _stage_activation(self, observed):
        return torch.cat((self._snapshot._activation, observed), dim=1)

    def _commit_activation(self, activation):
        self._snapshot._activation = activation

    @torch.no_grad()
    def advance(self, token):
        self._require_valid()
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
        # A failure after the call begins may have modified the owned cache.
        self._valid = False
        try:
            out = self._model(input_ids=token, past_key_values=self._cache, use_cache=True, logits_to_keep=1)
            if len(observed) != 1 or observed[0].shape[1] != 1:
                raise RuntimeError('boundary did not execute once for one token')
            activation = self._stage_activation(observed[0])
            self._cache = out.past_key_values
            self._snapshot._cache = self._cache
            self._commit_activation(activation)
            logits = out.logits.detach()
            self._valid = True
            return logits
        finally:
            hook.remove()

    def refresh(self):
        self._require_valid()
        return super().refresh()

    def cache_copy(self):
        self._require_valid()
        return super().cache_copy()
