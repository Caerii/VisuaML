
"""Minimum-norm response steps and low-rank address bases for recurrent edits."""
from __future__ import annotations

from operator import index
from types import MappingProxyType
from typing import Any, Callable, Mapping, Tuple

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


def guarded_response_patch(targets, guards, responses, radius):
    """Fit simultaneous linear read changes while keeping fixed guard reads unchanged.

    Return the minimum-norm matrix in the guard nullspace, scaled if needed to
    fit the Frobenius radius, plus its realized response error. Return None as
    the matrix when the projected target addresses lack full row rank.
    """
    targets = _finite_rows(targets, "targets")
    guards = _finite_rows(guards, "guards")
    responses = _finite_rows(responses, "responses")
    if not targets.shape[0] or responses.shape[0] != targets.shape[0]:
        raise ValueError("Supply a response vector for every target address.")
    if not np.isfinite(radius) or radius < 0:
        raise ValueError("Patch radius must be finite and nonnegative.")
    basis, witness = address_basis(targets, guards, rank=len(targets))
    coefficients, _, rank, _ = np.linalg.lstsq(targets @ basis, responses, rcond=1e-6)
    witness["response_rank"] = int(rank)
    if rank < len(targets):
        return None, witness
    patch = basis @ coefficients
    norm = float(np.linalg.norm(patch))
    if norm > radius:
        patch *= radius / norm
    witness.update(requested_patch_norm=norm,
                   response_error=float(np.linalg.norm(targets @ patch - responses)),
                   guard_error=float(np.linalg.norm(guards @ patch)))
    return patch, witness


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


def _as_vector(values: Any, name: str, size: int | None = None) -> np.ndarray:
    vector = np.asarray(values, dtype=np.float64)
    if vector.ndim == 0 and size is not None:
        vector = np.full(int(size), float(vector))
    if vector.ndim != 1 or not np.isfinite(vector).all():
        raise ValueError(f"{name} must be a finite one-dimensional vector.")
    if size is not None and vector.shape[0] != int(size):
        raise ValueError(f"{name} must report {int(size)} entries.")
    return vector


def linear_guard_limit(target, guard, *, radius, guard_tolerance=0.):
    """Maximize one linear target response under a norm and absolute guard limit.

    Returns the maximum response and a maximizing edit. The tolerance
    constrains the predicted change of the guard around its current value.
    """
    target = _as_vector(target, "target")
    guard = _as_vector(guard, "guard", len(target))
    radius, guard_tolerance = map(float, (radius, guard_tolerance))
    target_norm, guard_norm = np.linalg.norm(target), np.linalg.norm(guard)
    if not np.isfinite([radius, guard_tolerance, target_norm, guard_norm]).all() or min(radius, guard_tolerance) < 0:
        raise ValueError("The radius and tolerance must be finite and nonnegative, with finite row norms.")
    if not radius or not target_norm:
        return 0., np.zeros_like(target)
    direction = target / target_norm
    if not guard_norm or abs(guard @ direction) <= guard_tolerance / radius:
        return float(radius * target_norm), radius * direction

    # The optimum reaches the guard boundary. Spend the remaining radius
    # along the projection of the target onto the guard's nullspace.
    normal = guard / guard_norm
    parallel = float(target @ normal)
    axial_fraction = min(1., guard_tolerance / radius / guard_norm)
    axial = np.copysign(radius * axial_fraction, parallel)
    tangent = target - parallel * normal
    # Reproject to remove roundoff along the constrained axis, especially
    # when the two input rows are almost parallel.
    tangent -= (tangent @ normal) * normal
    tangent_norm = np.linalg.norm(tangent)
    edit = axial * normal
    if tangent_norm:
        budget = radius * np.sqrt((1. - axial_fraction) * (1. + axial_fraction))
        edit += budget * (tangent / tangent_norm)
    return float(target @ edit), edit


def response_weighted_step(target_jacobian, target_change, guard_jacobian, *,
                           radius, guard_weight=1., ridge=1e-6):
    """Fit a response-weighted edit in an orthonormal coordinate space.

    Minimize squared target response error plus weighted squared guard
    drift and ridge, with an L2 radius. The guard penalty is not a hard
    guard constraint. For a matrix edit represented as U @ X with
    orthonormal columns in U, the radius bounds its Frobenius norm.
    """
    targets = _finite_rows(target_jacobian, "target_jacobian").astype(np.float64, copy=False)
    guards = _finite_rows(guard_jacobian, "guard_jacobian").astype(np.float64, copy=False)
    change = _as_vector(target_change, "target_change", len(targets))
    radius, guard_weight, ridge = map(float, (radius, guard_weight, ridge))
    if targets.shape[1] != guards.shape[1] or not len(targets):
        raise ValueError("At least one target and a shared coordinate width are required.")
    if not np.isfinite([radius, guard_weight, ridge]).all() or radius < 0 or guard_weight < 0 or ridge <= 0:
        raise ValueError("Require a nonnegative radius and guard weight, and positive ridge.")
    design = np.concatenate((targets, np.sqrt(guard_weight) * guards))
    desired = np.concatenate((change, np.zeros(len(guards))))
    rhs = design.T @ desired
    if not np.isfinite(rhs).all():
        raise ValueError("The supplied responses exceed the numeric range of the solver.")
    shift = ridge
    if radius == 0 or not np.any(rhs):
        step = np.zeros(targets.shape[1])
    else:
        # The normal equations are solved in response space, not edit space.
        gram = design @ design.T
        if not np.isfinite(gram).all():
            raise ValueError("The supplied Jacobians exceed the numeric range of the solver.")
        eigenvalues, vectors = np.linalg.eigh(gram)
        eigenvalues = np.maximum(eigenvalues, 0.)
        projected = vectors.T @ desired
        spectral_rhs = np.sqrt(eigenvalues) * projected

        def radius_at(value):
            return np.linalg.norm(spectral_rhs / (eigenvalues + value))

        if radius_at(ridge) > radius:
            lo, hi = ridge, ridge + np.linalg.norm(spectral_rhs) / radius
            if not np.isfinite(hi):
                raise ValueError("The supplied scales exceed the numeric range of the solver.")
            for _ in range(72):
                mid = lo + (hi - lo) / 2
                if radius_at(mid) > radius:
                    lo = mid
                else:
                    hi = mid
            shift = hi
        step = design.T @ (vectors @ (projected / (eigenvalues + shift)))
        norm = np.linalg.norm(step)
        if norm > radius:
            # Enforce the radius against roundoff in the dual reconstruction.
            step *= radius / norm
    target_error = float(np.linalg.norm(targets @ step - change))
    guard_drift = float(np.linalg.norm(guards @ step))
    norm = float(np.linalg.norm(step))
    if not np.isfinite([target_error, guard_drift, norm]).all():
        raise ValueError("The solution exceeds the numeric range of the solver.")
    return step, {"target_error": target_error, "guard_drift": guard_drift,
                  "step_norm": norm, "dual_shift": shift, "gram_width": len(design),
                  "objective": target_error ** 2 + guard_weight * guard_drift ** 2 + ridge * norm ** 2}


def _jacobian(gradients: Callable[[np.ndarray], Any], point: np.ndarray, name: str, rows: int) -> np.ndarray:
    matrix = _finite_rows(gradients(point), name).astype(np.float64, copy=False)
    if matrix.shape != (int(rows), int(point.shape[0])):
        raise ValueError(f"{name} must be shaped ({int(rows)}, {int(point.shape[0])}).")
    return matrix


def constrained_edit(
    target_margins: Callable[[np.ndarray], Any],
    target_gradients: Callable[[np.ndarray], Any],
    guard_margins: Callable[[np.ndarray], Any],
    guard_gradients: Callable[[np.ndarray], Any],
    start: Any,
    goal: Any = 0.0,
    guard_floor: Any = 0.0,
    norm_cap: float = 1.0,
    step_radius: float = 0.25,
    max_iterations: int = 32,
    shrink: float = 0.5,
    line_search_steps: int = 12,
    tol: float = 1e-9,
) -> Tuple[np.ndarray, Mapping[str, Any]]:
    """Drive exact margins to their goals under a fixed norm cap.

    The margin callables report exact full-vocabulary values and decide every
    acceptance; the gradient callables supply the separately smoothed rows that
    only propose a direction. Targets already meeting their goal stay in the
    linear system, so competing targets are preserved rather than traded away.
    Displacement from the start is capped at norm_cap, each proposal is capped
    at step_radius, and a backtracking line search accepts only exact merit
    decreases. Evidence reports rank and infeasibility readings together with
    immutable per-iteration receipts.
    """
    origin = _as_vector(start, "start")
    if not all(np.isfinite(value) for value in (norm_cap, step_radius, shrink, tol)):
        raise ValueError("Norm cap, step radius, shrink, and tolerance must be finite.")
    if norm_cap < 0 or step_radius <= 0 or not 0 < shrink < 1 or tol < 0:
        raise ValueError("Norm cap must be nonnegative, step radius positive, and shrink inside the unit interval.")
    rounds = index(max_iterations)
    probes = index(line_search_steps)
    if rounds < 0 or probes < 1:
        raise ValueError("Iteration budget must be nonnegative and the line search needs at least one probe.")
    exact_targets = _as_vector(target_margins(origin), "target margins")
    exact_guards = _as_vector(guard_margins(origin), "guard margins")
    goals = _as_vector(goal, "goal", exact_targets.shape[0])
    floors = _as_vector(guard_floor, "guard floor", exact_guards.shape[0])

    def merit(targets: np.ndarray, guards: np.ndarray) -> float:
        return float(np.sum(np.maximum(goals - targets, 0.0)) + np.sum(np.maximum(floors - guards, 0.0)))

    point: np.ndarray = origin.copy()
    score: float = merit(exact_targets, exact_guards)
    receipts: list[Mapping[str, Any]] = []
    reason: str = "converged" if score <= tol else "iteration budget"
    rank: int = 0
    residual: float = 0.0
    requested: float = 0.0
    for round_index in range(rounds):
        if score <= tol:
            reason = "converged"
            break
        target_rows = _jacobian(target_gradients, point, "target gradients", exact_targets.shape[0])
        guard_rows = _jacobian(guard_gradients, point, "guard gradients", exact_guards.shape[0])
        demand = np.maximum(floors - exact_guards, 0.0)
        step, residual = bounded_step(target_rows, exact_targets, guard_rows, -demand, goals, step_radius)
        stacked = np.concatenate([target_rows, guard_rows], axis=0)
        rank = int(np.linalg.matrix_rank(stacked)) if stacked.size else 0
        requested = float(np.linalg.norm(np.concatenate([np.maximum(goals - exact_targets, 0.0), demand])))
        step_norm = float(np.linalg.norm(step))
        accepted, applied_norm = 0.0, 0.0
        if step_norm > tol:
            scale = 1.0
            for _ in range(probes):
                offset = (point + scale * step) - origin
                reach = float(np.linalg.norm(offset))
                if reach > norm_cap and reach > 0.0:
                    offset = offset * (norm_cap / reach)
                candidate = origin + offset
                trial_targets = _as_vector(target_margins(candidate), "target margins", exact_targets.shape[0])
                trial_guards = _as_vector(guard_margins(candidate), "guard margins", exact_guards.shape[0])
                trial = merit(trial_targets, trial_guards)
                preserves_targets = np.all(trial_targets + tol >= np.minimum(exact_targets, goals))
                preserves_guards = np.all(trial_guards + tol >= np.minimum(exact_guards, floors))
                if trial < score - tol and preserves_targets and preserves_guards:
                    applied_norm = float(np.linalg.norm(candidate - point))
                    point, exact_targets, exact_guards = candidate, trial_targets, trial_guards
                    score, accepted = trial, scale
                    break
                scale *= shrink
        receipts.append(MappingProxyType({
            "iteration": int(round_index),
            "step_norm": step_norm,
            "accepted_scale": accepted,
            "applied_step_norm": applied_norm,
            "merit": score,
            "residual": residual,
            "requested_change": requested,
            "rank": rank,
            "cap_reach": float(np.linalg.norm(point - origin)),
            "worst_target_deficit": (
                float(np.max(np.maximum(goals - exact_targets, 0.0))) if goals.size else 0.0
            ),
            "worst_guard_violation": (
                float(np.max(np.maximum(floors - exact_guards, 0.0))) if floors.size else 0.0
            ),
        }))
        if accepted == 0.0:
            reason = "stationary" if step_norm <= tol else "line search stalled"
            break
    else:
        reason = "converged" if score <= tol else "iteration budget"
    reach = float(np.linalg.norm(point - origin))
    evidence: Mapping[str, Any] = MappingProxyType({
        "stop_reason": reason,
        "feasible": bool(score <= tol),
        "merit": score,
        "iterations": len(receipts),
        "rank": rank,
        "residual": residual,
        "requested_change": requested,
        "unexplained_fraction": float(residual / requested) if requested > 0.0 else 0.0,
        "linearized_demand_unmatched": bool(reason != "converged" and residual > tol),
        "norm_cap": float(norm_cap),
        "step_radius": float(step_radius),
        "cap_reach": reach,
        "cap_active": bool(reach >= norm_cap - tol),
        "target_margins": tuple(exact_targets.tolist()),
        "guard_margins": tuple(exact_guards.tolist()),
        "receipts": tuple(receipts),
    })
    return point, evidence
