"""Pointwise Jacobian fingerprints for stacks of low-rank residual motifs."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ResidualJacobian:
    """Local derivative I + U V^T, with columns in ambient coordinates."""

    output_directions: np.ndarray
    input_directions: np.ndarray

    def __post_init__(self):
        left = np.array(self.output_directions, dtype=np.float64, copy=True)
        right = np.array(self.input_directions, dtype=np.float64, copy=True)
        if left.ndim != 2 or left.shape != right.shape or left.shape[0] == 0:
            raise ValueError("residual factors must have a common nonempty ambient dimension")
        if not np.isfinite(left).all() or not np.isfinite(right).all():
            raise ValueError("residual factors must be finite")
        left.setflags(write=False)
        right.setflags(write=False)
        object.__setattr__(self, "output_directions", left)
        object.__setattr__(self, "input_directions", right)


@dataclass(frozen=True)
class CompositionFingerprint:
    singular_values: np.ndarray
    active_dimension: int
    representation_elements: int
    basis: np.ndarray
    reduced_map: np.ndarray

    def fractional_residual(self, target, steps):
        """Squared loss fraction for linearized input fitting with step 1/||J||Â²."""
        target = np.asarray(target, dtype=np.float64)
        if target.shape != (len(self.singular_values),) or not np.isfinite(target).all() or not np.any(target):
            raise ValueError("target must be a finite nonzero ambient vector")
        if type(steps) is not int or steps < 0:
            raise ValueError("steps must be a nonnegative integer")
        maximum = self.singular_values[0]
        if maximum == 0:
            return 1.
        target = target/np.max(np.abs(target))
        projected = self.basis.T @ target
        orthogonal = target-self.basis @ projected
        # The complement is exactly unchanged by every residual Jacobian.
        left, singular, _ = np.linalg.svd(self.reduced_map, full_matrices=False)
        rates = 1-(singular/self.singular_values[0])**2
        active_loss = np.sum((left.T @ projected)**2 * rates**(2*steps))
        rest_rate = (1-self.singular_values[0]**-2) if len(singular) < len(target) else 0.
        return float((active_loss+np.sum(orthogonal**2)*rest_rate**(2*steps))/np.sum(target**2))


def compose_fingerprint(blocks):
    """Preserve alignment using an orthonormal basis for every factor column.

    Sequential order here is the order in which the blocks act on an input.
    Numerically small directions are discarded at the float64 rank tolerance.
    """
    blocks = tuple(blocks)
    if not blocks:
        raise ValueError("provide at least one residual Jacobian")
    width = blocks[0].input_directions.shape[0]
    if any(block.input_directions.shape[0] != width for block in blocks):
        raise ValueError("all residual blocks must have the same ambient dimension")
    columns = np.concatenate([
        factor for block in blocks for factor in (block.output_directions, block.input_directions)
    ], axis=1)
    if columns.shape[1] == 0:
        return CompositionFingerprint(np.ones(width), 0, 0, np.empty((width, 0)), np.empty((0, 0)))
    magnitude = np.max(np.abs(columns), axis=0)
    # Reciprocal changes of scale in U and V leave the derivative unchanged.
    # Determine the span from directions, independently of that scale gauge.
    directions = columns[:, magnitude > 0]/magnitude[magnitude > 0]
    if directions.shape[1] == 0:
        return CompositionFingerprint(np.ones(width), 0, columns.size, np.empty((width, 0)), np.empty((0, 0)))
    basis, scale, _ = np.linalg.svd(directions, full_matrices=False)
    threshold = np.finfo(np.float64).eps*max(directions.shape)*scale[0]
    basis = basis[:, scale > threshold]
    rank = basis.shape[1]
    reduced = np.eye(rank)
    for block in blocks:
        output = basis.T @ block.output_directions
        inputs = basis.T @ block.input_directions
        reduced += output @ (inputs.T @ reduced)
    if not np.isfinite(reduced).all():
        raise ValueError("composition exceeds float64 range")
    values = np.concatenate((np.linalg.svd(reduced, compute_uv=False), np.ones(width-rank)))
    return CompositionFingerprint(np.sort(values)[::-1], rank, columns.size, basis, reduced)
