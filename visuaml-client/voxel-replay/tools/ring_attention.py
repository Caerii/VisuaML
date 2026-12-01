"""Reflection components of messages on a cyclic token axis."""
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
