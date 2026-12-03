"""Experimental multi-boundary cache replay using cooperative version counters.

Direct storage edits, concurrent writes, changed buffers or configuration and
untrusted callers are outside the trust model. Not a security boundary.
"""
from copy import deepcopy

import torch

from qwen35_partial_cache import PartialPrefill


class MultiBoundaryPrefill:
    def __init__(self, model, ids, boundaries):
        if not boundaries or tuple(sorted(set(boundaries))) != tuple(boundaries):
            raise ValueError('boundaries must be a nonempty strictly increasing sequence')
        n = len(model.model.language_model.layers)
        if any(not isinstance(i, int) or isinstance(i, bool) or not 0 <= i < n for i in boundaries):
            raise ValueError('invalid boundary')
        self._model = model
        self._ids = ids.detach().clone()
        self._boundaries = tuple(boundaries)
        self._snapshots = {}
        self._capture_all()

    @property
    def activation_bytes(self):
        return sum(snapshot.activation_bytes for snapshot in self._snapshots.values())

    def _capture_all(self):
        text = self._model.model.language_model
        observed = {i: [] for i in self._boundaries[1:]}
        hooks = [text.layers[i].register_forward_pre_hook(
            lambda _m, args, index=i: observed[index].append(args[0].detach().clone())) for i in observed]
        try:
            first = PartialPrefill.capture(self._model, self._ids, self._boundaries[0])
        finally:
            for hook in hooks:
                hook.remove()
        if any(len(values) != 1 for values in observed.values()):
            raise RuntimeError('each boundary must execute exactly once')
        snapshots = {self._boundaries[0]: first}
        for i, values in observed.items():
            snap = PartialPrefill(self._model, i, values[0], first._cache, None)
            snap._versions = snap._signature()
            snapshots[i] = snap
        self._snapshots = snapshots

    def _retain_cache(self, cache, valid):
        """Extension point for alternative snapshot storage policies."""
        del cache, valid

    @torch.no_grad()
    def rebuild(self):
        if self._model.training:
            raise RuntimeError('evaluation mode required')
        valid = [i for i, snapshot in self._snapshots.items() if snapshot._signature() == snapshot._versions]
        if not valid:
            self._capture_all()
            return 'recapture', None, deepcopy(self._snapshots[self._boundaries[0]]._cache)
        boundary = max(valid)
        text = self._model.model.language_model
        observed = {i: [] for i in self._boundaries if i > boundary}
        hooks = [text.layers[i].register_forward_pre_hook(
            lambda _m, args, index=i: observed[index].append(args[0].detach().clone())) for i in observed]
        try:
            cache = self._snapshots[boundary].rebuild()
        finally:
            for hook in hooks:
                hook.remove()
        if any(len(values) != 1 for values in observed.values()):
            raise RuntimeError('each downstream boundary must execute exactly once')
        refreshed = {}
        for i, values in observed.items():
            snap = PartialPrefill(self._model, i, values[0], cache, None)
            snap._versions = snap._signature()
            refreshed[i] = snap
        self._snapshots.update(refreshed)
        self._retain_cache(cache, valid)
        # Callers may advance the returned cache; retain a separate snapshot.
        return 'partial', boundary, deepcopy(cache)
