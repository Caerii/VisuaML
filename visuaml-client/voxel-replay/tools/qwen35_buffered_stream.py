"""Experimental owned streaming with deferred activation concatenation."""
import torch

from qwen35_owned_stream import OwnedStreamingPartialPrefill


class BufferedOwnedStreaming(OwnedStreamingPartialPrefill):
    def __init__(self, snapshot):
        super().__init__(snapshot)
        self._chunks = []

    @property
    def token_count(self):
        return self._snapshot._activation.shape[1] + sum(chunk.shape[1] for chunk in self._chunks)

    @property
    def activation_bytes(self):
        return (self._snapshot.activation_bytes +
                sum(chunk.numel() * chunk.element_size() for chunk in self._chunks))

    def _stage_activation(self, observed):
        return observed

    def _commit_activation(self, activation):
        self._chunks.append(activation)

    @torch.no_grad()
    def refresh(self):
        self._require_valid()
        previous = self._snapshot._activation
        if self._chunks:
            self._snapshot._activation = torch.cat([previous, *self._chunks], dim=1)
        try:
            cache = self._snapshot.rebuild()
        except BaseException:
            self._snapshot._activation = previous
            raise
        self._cache = cache
        self._snapshot._cache = cache
        self._chunks.clear()
        self._versions = self._signature()
