"""VisuaML fast-weight trust region.

CPU/NumPy generation of a trust-region candidate step from a *target*
Jacobian (what we want to achieve) and a set of *guard* Jacobians (linear
constraints the step must not violate).

Model
-----
We look for a step ``s`` in R^n that

* matches the target to first order:      ``J_target @ s ~= delta_target``
* respects every linearized guard:        ``J_guard @ s <= guard_bound``
* stays inside the trust region:          ``||s||_2 <= radius``

The target part is solved with an SVD pseudo-inverse, giving the minimum-norm
solution ``s0`` in the row space of ``J_target``.  Because the SVD nullspace
basis ``V_null`` is orthogonal to ``s0``, any correction ``V_null @ z`` leaves
the linear residual untouched while moving freely with respect to the guards,
and norms add in quadrature (``||s||^2 == ||s0||^2 + ||z||^2``).  Guard
violation is then reduced by projected gradient descent over ``z`` inside the
remaining trust-region budget.

Everything returned is typed (see :class:`TrustRegionCandidate`) and the dose
actually handed back is *conservative*: the step is scaled down by a
backtracking ladder until the guards hold with a safety margin.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from operator import index
from typing import List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "GuardConstraint",
    "NullspaceEvidence",
    "TrustRegionCandidate",
    "detect_contradictory_guards",
    "generate_candidate",
]

_DEFAULT_RANK_TOL = 1e-10
_DEFAULT_FEAS_TOL = 1e-9


@dataclass(frozen=True)
class GuardConstraint:
    """A linearized guard: ``jacobian @ s <= bound`` (row-wise).

    Parameters
    ----------
    name:
        Human readable identifier, echoed back in diagnostics.
    jacobian:
        Array of shape ``(p, n)``; each row is one half-space normal.
    bound:
        Array of shape ``(p,)`` with the right-hand side of each half-space.
    """

    name: str
    jacobian: np.ndarray
    bound: np.ndarray

    def __post_init__(self) -> None:
        jac = np.atleast_2d(np.asarray(self.jacobian, dtype=float))
        bnd = np.atleast_1d(np.asarray(self.bound, dtype=float)).ravel()
        if jac.ndim != 2 or not np.isfinite(jac).all() or not np.isfinite(bnd).all():
            raise ValueError(f"guard {self.name!r}: jacobian and bounds must be finite and aligned")
        if bnd.shape[0] != jac.shape[0]:
            raise ValueError(
                f"guard {self.name!r}: bound has {bnd.shape[0]} entries "
                f"but jacobian has {jac.shape[0]} rows"
            )
        object.__setattr__(self, "jacobian", jac)
        object.__setattr__(self, "bound", bnd)


@dataclass(frozen=True)
class NullspaceEvidence:
    """SVD-derived evidence about the target Jacobian's nullspace.

    Attributes
    ----------
    singular_values:
        Singular values of ``J_target``, descending.
    rank:
        Number of singular values above ``rank_tol``.
    dimension:
        Dimension of the nullspace (``n - rank``).
    basis:
        Orthonormal nullspace basis, shape ``(n, dimension)``.
    rank_tol:
        Absolute threshold used to separate rank from nullspace.
    guard_leverage:
        For each guard row, the 2-norm of its projection onto the nullspace.
        A value near zero means that guard cannot be relieved without giving
        up target accuracy.
    """

    singular_values: np.ndarray
    rank: int
    dimension: int
    basis: np.ndarray
    rank_tol: float
    guard_leverage: np.ndarray


@dataclass(frozen=True)
class TrustRegionCandidate:
    """Result of :func:`generate_candidate`.

    Attributes
    ----------
    step:
        The conservatively dosed step actually proposed (shape ``(n,)``).
    raw_step:
        The undosed step found by the solver, before backtracking.
    predicted_feasible:
        ``True`` iff :attr:`step` satisfies every guard and the trust region
        within ``feas_tol``.
    achieved_linear_residual:
        ``||J_target @ step - delta_target||_2`` for the dosed step.
    realized_dose:
        Backtracking factor in ``[0, 1]`` applied to :attr:`raw_step`.
    step_norm:
        ``||step||_2``.
    guard_margins:
        ``guard_bound - J_guard @ step`` stacked over all guards; negative
        entries are violations.
    violated_guards:
        Names of guards violated by :attr:`step` (empty when feasible).
    contradictions:
        Guard row pairs proven mutually unsatisfiable, see
        :func:`detect_contradictory_guards`.
    nullspace:
        SVD evidence, see :class:`NullspaceEvidence`.
    notes:
        Short free-form diagnostics.
    """

    step: np.ndarray
    raw_step: np.ndarray
    predicted_feasible: bool
    achieved_linear_residual: float
    realized_dose: float
    step_norm: float
    guard_margins: np.ndarray
    violated_guards: Tuple[str, ...]
    contradictions: Tuple[Tuple[str, int, str, int, float], ...]
    nullspace: NullspaceEvidence
    notes: Tuple[str, ...] = field(default=())


def _stack_guards(
    guards: Sequence[GuardConstraint], n: int
) -> Tuple[np.ndarray, np.ndarray, List[Tuple[str, int]]]:
    """Stack guards into ``(G, b, labels)`` with one label per row."""
    mats: List[np.ndarray] = []
    bnds: List[np.ndarray] = []
    labels: List[Tuple[str, int]] = []
    for guard in guards:
        if guard.jacobian.shape[1] != n:
            raise ValueError(
                f"guard {guard.name!r}: expected {n} columns, "
                f"got {guard.jacobian.shape[1]}"
            )
        mats.append(guard.jacobian)
        bnds.append(guard.bound)
        labels.extend((guard.name, i) for i in range(guard.jacobian.shape[0]))
    if not mats:
        return np.zeros((0, n)), np.zeros((0,)), labels
    return np.vstack(mats), np.concatenate(bnds), labels


def detect_contradictory_guards(
    guards: Sequence[GuardConstraint],
    n: Optional[int] = None,
    angle_tol: float = 1e-8,
    *,
    radius: float | None = None,
) -> Tuple[Tuple[str, int, str, int, float], ...]:
    """Find pairs of guard rows that cannot hold simultaneously.

    Two rows ``g_i @ s <= b_i`` and ``g_j @ s <= b_j`` with antiparallel
    normals (``g_j == -c * g_i`` for some ``c > 0``) imply
    ``0 <= b_i + b_j / c``.  If that scalar is negative the pair is
    unsatisfiable for *every* ``s``, which is a certificate of infeasibility
    independent of the trust region. For nearly opposite rows, a finite
    radius may still certify that their required correction cannot fit.
    Without a radius, only exactly opposite normalized rows are certified.

    Returns a tuple of ``(name_i, row_i, name_j, row_j, slack)`` where
    ``slack < 0`` is the proven deficit.  An empty tuple means no pairwise
    contradiction was found (it does *not* prove feasibility).
    """
    if n is None:
        n = guards[0].jacobian.shape[1] if guards else 0
    G, b, labels = _stack_guards(guards, n)
    found: List[Tuple[str, int, str, int, float]] = []
    if not np.isfinite(angle_tol) or not 0 <= angle_tol < 1:
        raise ValueError("angle_tol must be finite and smaller than one")
    if radius is not None and (not np.isfinite(radius) or radius < 0):
        raise ValueError("radius must be finite and nonnegative")
    norms = np.linalg.norm(G, axis=1)
    for i in range(G.shape[0]):
        if norms[i] == 0 or (radius is not None and norms[i] <= angle_tol):
            lower_slack = b[i] + (radius or 0) * norms[i]
            if lower_slack < -angle_tol:
                name, row = labels[i]
                found.append((name, row, name, row, float(lower_slack)))
            if norms[i] == 0:
                continue
        left = G[i] / norms[i]
        for j in range(i + 1, G.shape[0]):
            if norms[j] == 0:
                continue
            right = G[j] / norms[j]
            if float(left @ right) > -1.0 + angle_tol:
                continue
            combined_norm = np.linalg.norm(left + right)
            if radius is None and combined_norm != 0:
                continue
            slack = float(b[i] / norms[i] + b[j] / norms[j] + (radius or 0) * combined_norm)
            if slack < -angle_tol:
                name_i, row_i = labels[i]
                name_j, row_j = labels[j]
                found.append((name_i, row_i, name_j, row_j, slack))
    return tuple(found)


def _project_ball(vec: np.ndarray, radius: float) -> np.ndarray:
    """Euclidean projection of ``vec`` onto the ball of given radius."""
    if radius <= 0.0:
        return np.zeros_like(vec)
    nrm = float(np.linalg.norm(vec))
    if nrm <= radius or nrm == 0.0:
        return vec
    return vec * (radius / nrm)


def generate_candidate(
    target_jacobian: np.ndarray,
    delta_target: np.ndarray,
    guards: Sequence[GuardConstraint] = (),
    radius: float = 1.0,
    *,
    rank_tol: float = _DEFAULT_RANK_TOL,
    feas_tol: float = _DEFAULT_FEAS_TOL,
    safety_margin: float = 0.0,
    max_iter: int = 200,
    dose_ladder: Sequence[float] = (1.0, 0.75, 0.5, 0.25, 0.125, 0.0625, 0.0),
) -> TrustRegionCandidate:
    """Generate a guarded trust-region candidate step.

    Parameters
    ----------
    target_jacobian:
        Array ``(m, n)`` mapping a step to target-space change.
    delta_target:
        Desired target-space change, shape ``(m,)``.
    guards:
        Linearized guards, each ``J_guard @ s <= bound``.
    radius:
        Trust-region radius (2-norm bound on the step).
    rank_tol:
        Singular values at or below this are treated as nullspace directions.
    feas_tol:
        Slack allowed when declaring the candidate feasible.
    safety_margin:
        Extra margin demanded of every guard during dosing; the candidate is
        shrunk until ``J_guard @ step <= bound - safety_margin`` where that is
        attainable.
    max_iter:
        Projected-gradient iterations used to steer inside the nullspace.
    dose_ladder:
        Descending backtracking factors tried in order; the first one meeting
        the guards (with margin) is the realized dose.

    Returns
    -------
    TrustRegionCandidate
        Typed result; inspect ``predicted_feasible`` before applying ``step``.
    """
    J = np.atleast_2d(np.asarray(target_jacobian, dtype=float))
    dy = np.atleast_1d(np.asarray(delta_target, dtype=float)).ravel()
    if J.shape[0] != dy.shape[0]:
        raise ValueError(
            f"delta_target has {dy.shape[0]} entries but target_jacobian "
            f"has {J.shape[0]} rows"
        )
    if J.ndim != 2 or not np.isfinite(J).all() or not np.isfinite(dy).all():
        raise ValueError("target Jacobian and change must be finite and aligned")
    tolerances = (radius, rank_tol, feas_tol, safety_margin)
    if not all(np.isfinite(v) and v >= 0 for v in tolerances):
        raise ValueError("radius and tolerances must be finite and non-negative")
    max_iter = index(max_iter)
    dose_ladder = tuple(dose_ladder)
    if max_iter < 0 or not dose_ladder or any(not np.isfinite(v) or not 0 <= v <= 1 for v in dose_ladder):
        raise ValueError("invalid iteration count or dose ladder")
    n = J.shape[1]
    guards = tuple(guards)
    notes: List[str] = []

    # --- SVD: minimum-norm target solution + nullspace evidence -------------
    U, sv, Vt = np.linalg.svd(J, full_matrices=True)
    rank = int(np.sum(sv > rank_tol))
    V_null = Vt[rank:].T  # (n, n - rank)
    inv_sv = np.zeros_like(sv)
    inv_sv[:rank] = 1.0 / sv[:rank]
    s0 = Vt[: sv.shape[0]].T @ (inv_sv * (U[:, : sv.shape[0]].T @ dy))

    s0_norm = float(np.linalg.norm(s0))
    if s0_norm > radius:
        s0 = _project_ball(s0, radius)
        notes.append(
            f"target solution clipped to trust region ({s0_norm:.3e} > {radius:.3e})"
        )
        s0_norm = float(np.linalg.norm(s0))

    G, b, labels = _stack_guards(guards, n)
    leverage = (
        np.linalg.norm(G @ V_null, axis=1)
        if G.shape[0] and V_null.shape[1]
        else np.zeros(G.shape[0])
    )
    evidence = NullspaceEvidence(
        singular_values=sv,
        rank=rank,
        dimension=n - rank,
        basis=V_null,
        rank_tol=float(rank_tol),
        guard_leverage=leverage,
    )

    contradictions = detect_contradictory_guards(guards, n, radius=radius)
    if contradictions:
        notes.append(f"{len(contradictions)} contradictory guard pair(s) detected")

    # --- Steer inside the nullspace to relieve guard violations -------------
    z_budget = float(np.sqrt(max(radius**2 - s0_norm**2, 0.0)))
    z = np.zeros(V_null.shape[1])
    if G.shape[0] and V_null.shape[1] and z_budget > 0.0 and not contradictions:
        A = G @ V_null  # (p, k)
        resid0 = G @ s0 - b
        lip = 2.0 * float(np.linalg.norm(A, 2)) ** 2
        step_size = 1.0 / lip if lip > 0.0 else 0.0
        for _ in range(max_iter):
            viol = np.maximum(A @ z + resid0 + safety_margin, 0.0)
            if not np.any(viol > 0.0):
                break
            grad = 2.0 * (A.T @ viol)
            z = _project_ball(z - step_size * grad, z_budget)
    raw_step = s0 + (V_null @ z if V_null.shape[1] else 0.0)

    # --- Conservative dosing ------------------------------------------------
    def _margins(candidate: np.ndarray) -> np.ndarray:
        return b - G @ candidate if G.shape[0] else np.zeros(0)

    dose = 0.0
    step = np.zeros(n)
    for factor in dose_ladder:
        trial = raw_step * factor
        margins = _margins(trial)
        ok_guards = margins.size == 0 or bool(
            np.all(margins >= safety_margin - feas_tol)
        )
        ok_ball = float(np.linalg.norm(trial)) <= radius + feas_tol
        if ok_guards and ok_ball:
            dose, step = float(factor), trial
            break
    else:  # pragma: no cover - ladder ending in 0.0 always terminates above
        notes.append("no dose on the ladder satisfied the guards")

    if dose < 1.0:
        notes.append(f"dose backed off to {dose:.4g}")

    margins = _margins(step)
    violated = tuple(
        sorted(
            {
                labels[i][0]
                for i in range(margins.shape[0])
                if margins[i] < -feas_tol
            }
        )
    )
    feasible = (
        not contradictions
        and not violated
        and float(np.linalg.norm(step)) <= radius + feas_tol
    )
    residual = float(np.linalg.norm(J @ step - dy))

    return TrustRegionCandidate(
        step=step,
        raw_step=raw_step,
        predicted_feasible=bool(feasible),
        achieved_linear_residual=residual,
        realized_dose=dose,
        step_norm=float(np.linalg.norm(step)),
        guard_margins=margins,
        violated_guards=violated,
        contradictions=contradictions,
        nullspace=evidence,
        notes=tuple(notes),
    )


def _self_check() -> None:
    """Executable self-check focused on contradictory guards.

    Run with ``python trust_region.py``.  Raises :class:`AssertionError` on
    the first inconsistency; prints a one-line summary per scenario otherwise.
    """
    # 1. Directly contradictory guards: s[0] <= -1 and -s[0] <= -1 (s[0] >= 1).
    contradictory = [
        GuardConstraint("upper", np.array([[1.0, 0.0]]), np.array([-1.0])),
        GuardConstraint("lower", np.array([[-1.0, 0.0]]), np.array([-1.0])),
    ]
    res = generate_candidate(
        np.eye(2), np.array([1.0, 1.0]), contradictory, radius=5.0
    )
    assert res.contradictions, "antiparallel guards must be reported"
    assert res.predicted_feasible is False, "contradictory guards cannot be feasible"
    assert res.realized_dose == 0.0, "contradictory guards must dose to zero"
    assert np.allclose(res.step, 0.0)
    print(f"[1] contradictory guards -> feasible={res.predicted_feasible} "
          f"dose={res.realized_dose} contradictions={len(res.contradictions)}")

    # 2. Degenerate row 0 @ s <= -1 is self-contradictory.
    degenerate = [GuardConstraint("zero", np.zeros((1, 2)), np.array([-1.0]))]
    res = generate_candidate(np.eye(2), np.array([1.0, 0.0]), degenerate, radius=1.0)
    assert res.contradictions and res.predicted_feasible is False
    print(f"[2] degenerate guard    -> feasible={res.predicted_feasible} "
          f"contradictions={len(res.contradictions)}")

    # 3. Tight but satisfiable guards: -1 <= s[0] <= 1 is *not* a contradiction.
    tight = [
        GuardConstraint("upper", np.array([[1.0, 0.0]]), np.array([1.0])),
        GuardConstraint("lower", np.array([[-1.0, 0.0]]), np.array([1.0])),
    ]
    res = generate_candidate(np.eye(2), np.array([0.5, 0.0]), tight, radius=2.0)
    assert not res.contradictions, "a satisfiable box must not look contradictory"
    assert res.predicted_feasible and res.realized_dose == 1.0
    assert res.achieved_linear_residual < 1e-9
    print(f"[3] satisfiable box     -> feasible={res.predicted_feasible} "
          f"dose={res.realized_dose} residual={res.achieved_linear_residual:.2e}")

    # 4. Rank-deficient target: the nullspace absorbs the guard, residual stays 0.
    J = np.array([[1.0, 0.0, 0.0]])
    guard = [GuardConstraint("budget", np.array([[0.0, 1.0, 1.0]]), np.array([-2.0]))]
    res = generate_candidate(J, np.array([1.0]), guard, radius=5.0)
    assert res.nullspace.dimension == 2 and res.nullspace.rank == 1
    assert res.nullspace.guard_leverage[0] > 0.0, "guard should be steerable"
    assert res.predicted_feasible, res.violated_guards
    assert res.achieved_linear_residual < 1e-6
    print(f"[4] nullspace steering  -> feasible={res.predicted_feasible} "
          f"nullity={res.nullspace.dimension} "
          f"residual={res.achieved_linear_residual:.2e}")

    # 5. Unsteerable guard (no nullspace leverage) must dose down, not lie.
    unsteerable = [
        GuardConstraint("hard", np.array([[1.0, 0.0]]), np.array([0.25]))
    ]
    res = generate_candidate(
        np.eye(2), np.array([1.0, 0.0]), unsteerable, radius=5.0
    )
    assert res.realized_dose < 1.0, "must back off when the guard cannot be steered"
    assert res.predicted_feasible and res.achieved_linear_residual > 0.0
    print(f"[5] unsteerable guard   -> dose={res.realized_dose} "
          f"residual={res.achieved_linear_residual:.2e}")

    print("self-check: all scenarios consistent")


if __name__ == "__main__":
    _self_check()
