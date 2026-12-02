
"""Minimum-norm response steps and low-rank address bases for recurrent edits."""
from operator import index

import numpy as np


def _finite_rows(data, name):
    rows = np.asarray(data)
    if rows.ndim != 2 or rows.dtype.kind not in "fiu" or not np.isfinite(rows).all():
        raise ValueError(f"{name} must be a finite two-dimensional matrix.")
    return rows


def address_basis(targets, guards, rank, rtol=1e-7):
    """Return orthonormal columns spanning retained protected target addresses.

    Targets and guards have one address per row and share an address width.
    The result is padded with zero columns when fewer than rank directions
    are available. The accompanying evidence reports the actual rank.
    """
    targets = _finite_rows(targets, "targets")
    guards = _finite_rows(guards, "guards")
    rank = index(rank)
    if targets.shape[1] != guards.shape[1]:
        raise ValueError("Targets and guards must use the same address width.")
    if rank < 0 or not np.isfinite(rtol) or not 0 < rtol < 1:
        raise ValueError("Rank must be nonnegative and rtol must be between zero and one.")
    _, spectrum, directions = np.linalg.svd(guards, full_matrices=False)
    protected = int(np.count_nonzero(spectrum > spectrum[0] * rtol)) if spectrum.size else 0
    space = directions[:protected]
    residual = targets - (targets @ space.T) @ space
    _, scale, vectors = np.linalg.svd(residual, full_matrices=False)
    target_norm = max(float(np.linalg.norm(targets)), 1e-30)
    used = min(rank, int(np.count_nonzero(scale > target_norm * rtol)))
    basis = np.zeros((targets.shape[1], rank))
    basis[:, :used] = vectors[:used].T
    return basis, {
        "protected_rank": protected,
        "edit_rank": used,
        "singular_values": scale.tolist(),
        "free_address_fractions": (
            np.linalg.norm(residual, axis=1) / np.maximum(np.linalg.norm(targets, axis=1), 1e-30)
        ).tolist(),
        "guard_basis_max_abs": float(np.max(np.abs(guards @ basis))) if guards.size and rank else 0.0,
    }


def bounded_step(target_jacobian, target_margin, guard_jacobian, guard_change, goal, radius):
    """Build the smallest linearized correction and clip it to a trust radius.

    The residual describes the linear system before clipping. Native behavior
    and any further restriction on total dose must be checked by the caller.
    """
    targets = _finite_rows(target_jacobian, "target_jacobian")
    guards = _finite_rows(guard_jacobian, "guard_jacobian")
    margins = np.asarray(target_margin, dtype=np.float64)
    changes = np.asarray(guard_change, dtype=np.float64)
    goals = np.asarray(goal, dtype=np.float64)
    if targets.shape[1] != guards.shape[1] or margins.shape != (len(targets),) or changes.shape != (len(guards),):
        raise ValueError("Each Jacobian must share a parameter space and have one response per row.")
    if goals.shape not in ((), margins.shape) or not all(np.isfinite(x).all() for x in (margins, changes, goals)):
        raise ValueError("Target margins, goals, and guard changes must be finite and aligned.")
    if not np.isfinite(radius) or radius < 0:
        raise ValueError("Trust radius must be finite and nonnegative.")
    a = np.concatenate([targets, guards], axis=0)
    b = np.concatenate([np.maximum(goals - margins, 0), -changes])
    if not a.size:
        return np.zeros(targets.shape[1]), float(np.linalg.norm(b))
    u, spectrum, vh = np.linalg.svd(a, full_matrices=False)
    rank = int(np.count_nonzero(spectrum > max(spectrum[0], 1e-30) * 1e-6))
    projected = u[:, :rank].T @ b
    step = vh[:rank].T @ (projected / spectrum[:rank])
    residual = float(np.linalg.norm(a @ step - b))
    norm = np.linalg.norm(step)
    if norm > radius:
        step *= radius / norm
    return step, residual
