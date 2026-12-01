"""Reflection components of messages on a cyclic token axis."""
from math import sqrt

import torch


def ring_components(weights, values):
    """Split a cyclic weighted sum into reflection-even and reflection-odd maps.

    The caller supplies reflection-equivariant pair weights and tokenwise values.
    The diagonal and the diametrically opposite position have zero orientation.
    Both outputs retain the input token order.
    """
    if weights.ndim < 2 or weights.shape[-1] != weights.shape[-2]:
        raise ValueError("weights must end in a square token-by-token matrix")
    length = weights.shape[-1]
    if not length or values.ndim < 2 or values.shape[-2] != length:
        raise ValueError("values must have the same nonempty token axis as weights")
    position = torch.arange(length, device=weights.device)
    displacement = (position[:, None] - position) % length
    orientation = (length - 2 * displacement).sign() * (displacement != 0)
    return weights @ values, (weights * orientation) @ values


def align_reflection(original, aligned_reflection):
    """Return the average and half-difference of aligned outputs."""
    return (original + aligned_reflection) / 2, (original - aligned_reflection) / 2


def ring_distance_difference(values, distance, normalize):
    """Dot-weighted directional message from just two neighbors per token.

    The normalizer receives two scores and an all-visible mask. Restricting
    attention to a fixed distance avoids constructing a token-by-token matrix.
    """
    if values.ndim < 2 or not values.shape[-1]:
        raise ValueError("expected nonempty token features")
    length = values.shape[-2]
    if type(distance) is not int or not 1 <= distance < (length + 1) // 2:
        raise ValueError("exact distance needs distinct clockwise and counterclockwise neighbors")
    left = values.roll(distance, dims=-2)
    right = values.roll(-distance, dims=-2)
    scores = torch.stack(((values * left).sum(dim=-1), (values * right).sum(dim=-1)), dim=-1)
    weights = normalize(scores / sqrt(values.shape[-1]), torch.ones(2, dtype=torch.bool, device=values.device))
    return weights[..., :1] * left - weights[..., 1:] * right
