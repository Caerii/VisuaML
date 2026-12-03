"""Experimental shared cache storage for valid Qwen3.5 boundary snapshots.

Shares the cooperative version-counter trust assumptions and limitations of
MultiBoundaryPrefill. Returned caches remain independent copies.
"""
from qwen35_multiboundary_cache import MultiBoundaryPrefill


class SharedMultiBoundaryPrefill(MultiBoundaryPrefill):
    def _retain_cache(self, cache, valid):
        for boundary in valid:
            self._snapshots[boundary]._cache = cache
