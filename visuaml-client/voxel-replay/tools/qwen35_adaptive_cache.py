"""Experimental partial prefill with a version-check/full-recapture fallback.

Assumes all relevant upstream writes increment PyTorch version counters and
no concurrent or untracked runtime mutation. It is not a security boundary.
"""
from copy import deepcopy

from qwen35_partial_cache import PartialPrefill


class AdaptivePartialPrefill:
    def __init__(self, model, ids, boundary):
        self._model = model
        self._ids = ids.detach().clone()
        self._boundary = boundary
        self._snapshot = PartialPrefill.capture(model, self._ids, boundary)

    @property
    def activation_bytes(self):
        return self._snapshot.activation_bytes

    def rebuild(self):
        if self._model.training:
            raise RuntimeError('evaluation mode required')
        if self._snapshot._signature() != self._snapshot._versions:
            self._snapshot = PartialPrefill.capture(self._model, self._ids, self._boundary)
            return 'recapture', deepcopy(self._snapshot._cache)
        return 'partial', self._snapshot.rebuild()
