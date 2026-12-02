"""Minimum-norm steps and low-rank address bases for recurrent edits."""
import numpy as np


def address_basis(targets, guards, rank, rtol=1e-7):
    """Return orthonormal columns spanning retained protected target addresses."""
    _, spectrum, directions = np.linalg.svd(guards, full_matrices=False)
    protected = int(np.count_nonzero(spectrum > spectrum[0] * rtol)) if spectrum.size else 0
    space = directions[:protected]
    residual = targets - (targets @ space.T) @ space
    _, scale, vectors = np.linalg.svd(residual, full_matrices=False)
    tolerance = max(float(np.linalg.norm(targets)), 1e-30) * rtol
    used = min(rank, int(np.count_nonzero(scale > tolerance)))
    basis = np.zeros((targets.shape[1], rank))
    basis[:, :used] = vectors[:used].T
    return basis, {
        "protected_rank": protected, "edit_rank": used, "singular_values": scale.tolist(),
        "free_address_fractions": (np.linalg.norm(residual, axis=1) /
                                    np.maximum(np.linalg.norm(targets, axis=1), 1e-30)).tolist(),
        "guard_basis_max_abs": float(np.max(np.abs(guards @ basis))) if guards.size else 0.0,
    }


def bounded_step(target_jacobian, target_margin, guard_jacobian, guard_change, goal, radius):
    """Build the smallest linearized correction and clip it to a trust radius."""
    a = np.concatenate([target_jacobian, guard_jacobian], axis=0)
    b = np.concatenate([np.maximum(goal - target_margin, 0), -guard_change])
    if not a.size:
        return np.zeros(target_jacobian.shape[1]), 0.0
    u, spectrum, vh = np.linalg.svd(a, full_matrices=False)
    rank = int(np.count_nonzero(spectrum > max(spectrum[0], 1e-30) * 1e-6))
    projected = u[:, :rank].T @ b
    step = vh[:rank].T @ (projected / spectrum[:rank])
    residual = float(np.linalg.norm(a @ step - b))
    norm = np.linalg.norm(step)
    if norm > radius:
        step *= radius / norm
    return step, residual
