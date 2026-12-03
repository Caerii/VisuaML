"""Compile selected fixed-stream gated-delta reads into affine maps of memory."""

from dataclasses import dataclass

import numpy as np

from .retention import _coerce_gate


def _finite_matrix(value, name):
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 2 or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a finite matrix.")
    return array


@dataclass(frozen=True, slots=True)
class DeltaReadProgram:
    """Rows of the transported read and their value-space offsets."""

    influence: np.ndarray
    offset: np.ndarray

    def evaluate(self, memory):
        """Evaluate the selected reads on a state or batch of states."""
        state = np.asarray(memory, dtype=np.float64)
        if (state.ndim < 2 or state.shape[-2:] != (self.influence.shape[1], self.offset.shape[1])
                or not np.isfinite(state).all()):
            raise ValueError("Memory must have the program's finite key-by-value shape.")
        return self.influence @ state + self.offset

    def edit_shift(self, left, right):
        """Apply the read Jacobian to edits in factored form, left @ right."""
        left, right = np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64)
        if (left.ndim < 2 or right.ndim < 2 or left.shape[-2] != self.influence.shape[1]
                or right.shape[-1] != self.offset.shape[1] or left.shape[-1] != right.shape[-2]
                or not np.isfinite(left).all() or not np.isfinite(right).all()):
            raise ValueError("Edit factors must have compatible finite key, rank, and value axes.")
        return (self.influence @ left) @ right

    def pullback_edit_key(self, read_gradient, value_direction):
        """Map downstream read gradients to the key factor of a rank-one edit.

        Leading axes of read_gradient index any batch of scalar objectives.
        Its last two axes are selected read and value. The value factor
        is fixed, so the returned gradients only span the key dimension.
        """
        gradient = np.asarray(read_gradient, dtype=np.float64)
        value = np.asarray(value_direction, dtype=np.float64)
        if (gradient.ndim < 2 or gradient.shape[-2:] != self.offset.shape
                or value.shape != (self.offset.shape[1],)
                or not np.isfinite(gradient).all() or not np.isfinite(value).all()):
            raise ValueError("Use finite read gradients and one value vector of the program's dimensions.")
        return (gradient @ value) @ self.influence

    def pullback_edit_value(self, read_gradient, key_direction):
        """Map downstream read gradients to the value factor with a fixed key."""
        gradient = np.asarray(read_gradient, dtype=np.float64)
        key = np.asarray(key_direction, dtype=np.float64)
        if (gradient.ndim < 2 or gradient.shape[-2:] != self.offset.shape
                or key.shape != (self.influence.shape[1],)
                or not np.isfinite(gradient).all() or not np.isfinite(key).all()):
            raise ValueError("Use finite read gradients and one key vector of the program's dimensions.")
        return gradient.swapaxes(-2, -1) @ (self.influence @ key)


def compile_delta_reads(keys, values, queries, steps, decays=1., betas=1.):
    """Compile queries at the listed number of completed writes.

    Keys and queries are effective operands, with any model-specific
    normalization and scale already applied. Writes are held fixed across
    initial memory states. Step zero reads the initial memory directly.
    """
    keys = _finite_matrix(keys, "Keys")
    values = _finite_matrix(values, "Values")
    queries = _finite_matrix(queries, "Queries")
    steps = np.asarray(steps)
    n, d_key = keys.shape
    if (values.shape[0] != n or queries.shape[1] != d_key or steps.shape != (len(queries),)
            or not np.issubdtype(steps.dtype, np.integer) or np.any(steps < 0) or np.any(steps > n)):
        raise ValueError("Use matching write operands and one integer read step in [0, writes] per query.")
    a = _coerce_gate(decays, n, "decays")
    b = _coerce_gate(betas, n, "betas")
    order = np.argsort(steps, kind="stable")
    sorted_steps = steps[order]
    influence = queries[order].copy()
    offset = np.zeros((len(queries), values.shape[1]), dtype=np.float64)
    if len(queries):
        for i in range(int(sorted_steps[-1]) - 1, -1, -1):
            start = sorted_steps.searchsorted(i, side="right")
            active = influence[start:]
            signal = (active @ keys[i]) * b[i]
            offset[start:] += signal[:, None] * values[i]
            active[:] = a[i] * (active - signal[:, None] * keys[i])
    inverse = np.argsort(order)
    influence, offset = influence[inverse], offset[inverse]
    influence.flags.writeable = False
    offset.flags.writeable = False
    return DeltaReadProgram(influence, offset)
