"""Conservative layer-cache boundaries for a sequential decoder.

The caller must classify the updated operation correctly. This helper describes
dependency structure; it does not inspect a model or prove that its layout fits.
"""
from dataclasses import dataclass
from typing import Literal

Placement = Literal['before_layer_cache', 'after_layer_cache', 'after_all_layers']


@dataclass(frozen=True)
class CacheFrontier:
    unaffected_layers: tuple[int, ...]
    potentially_stale_layers: tuple[int, ...]


def cache_frontier(num_layers: int, placement: Placement, layer: int | None = None) -> CacheFrontier:
    """Classify layer caches; potentially stale does not mean actually changed."""
    if not isinstance(num_layers, int) or isinstance(num_layers, bool) or num_layers <= 0:
        raise ValueError('num_layers must be a positive integer')
    if placement == 'after_all_layers':
        if layer is not None:
            raise ValueError('after_all_layers does not take a layer')
        boundary = num_layers
    elif placement in ('before_layer_cache', 'after_layer_cache'):
        if not isinstance(layer, int) or isinstance(layer, bool) or not 0 <= layer < num_layers:
            raise ValueError('layer must be an index within the model')
        boundary = layer + (placement == 'after_layer_cache')
    else:
        raise ValueError(f'unknown placement: {placement}')
    return CacheFrontier(tuple(range(boundary)), tuple(range(boundary, num_layers)))
