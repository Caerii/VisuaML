"""Build and refine value directions at fixed edit norm and target projection."""

import numpy as np

from .constraints import _as_vector, _finite_rows, bounded_step


def _guard_null_projection(vector, guards):
    rows = _finite_rows(guards, "guards").astype(np.float64, copy=False)
    if rows.shape[1] != vector.shape[-1]:
        raise ValueError("Guard rows must use the value vector's dimension.")
    norms = np.linalg.norm(rows, axis=1)
    useful = norms > 1e-12
    _, spectrum, vectors = np.linalg.svd(rows[useful] / norms[useful, None], full_matrices=False)
    rank = int(np.count_nonzero(spectrum > spectrum[0] * 1e-9)) if spectrum.size else 0
    basis = vectors[:rank]
    return vector - (vector @ basis.T) @ basis


def max_guarded_value_projection(reference, guards):
    """Largest cosine with the reference in the guard nullspace."""
    return float(np.linalg.norm(_guard_null_projection(_unit(reference, "reference"), guards)))


def _unit(vector, name):
    vector = _as_vector(vector, name)
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm <= 1e-12:
        raise ValueError(f"{name} must have a positive finite norm.")
    return vector / norm


class FixedValueProjection:
    """Unit value vectors with a specified scalar projection on a reference."""

    def __init__(self, reference, cosine):
        self.reference = _unit(reference, "reference")
        self.cosine = float(cosine)
        if not 0 <= self.cosine < 1:
            raise ValueError("Expected a cosine in [0, 1).")
        self.radius = np.sqrt(1 - self.cosine**2)

    def guarded_direction(self, guards, preference):
        """Find the closest feasible guarded direction to a shared preference."""
        preference = _as_vector(preference, "preference", len(self.reference))
        reference, other = _guard_null_projection(np.stack((self.reference, preference)), guards)
        norm = np.linalg.norm(reference)
        if norm <= 1e-12 or self.cosine > norm:
            raise ValueError("The target projection is infeasible for these guards.")
        axis = reference / norm
        axial = self.cosine / norm
        perpendicular = other - (other @ axis) * axis
        return axial * axis + np.sqrt(max(0., 1. - axial**2)) * _unit(perpendicular, "tangent preference")

    def correction_candidates(self, current, jacobian, residual, scales=(1., .5, .25)):
        """Take bounded linearized steps, then restore the exact sphere constraints."""
        current = _as_vector(current, "current", len(self.reference))
        jacobian = _finite_rows(jacobian, "jacobian").astype(np.float64, copy=False)
        residual = _as_vector(residual, "residual", jacobian.shape[0])
        if (jacobian.shape[1] != len(self.reference) or abs(np.linalg.norm(current) - 1.) > 1e-8
                or abs(current @ self.reference - self.cosine) > 1e-8):
            raise ValueError("Current direction must lie on the fixed-projection sphere.")
        normal = (current - self.cosine * self.reference) / self.radius
        axes = np.stack((self.reference, normal))
        tangent_jac = jacobian - (jacobian @ axes.T) @ axes
        # Treat the signed native residual as a response to cancel, including
        # cases whose drift has the opposite sign from the clean margin.
        step, _ = bounded_step(np.empty((0, len(current))), np.empty(0), tangent_jac, residual,
                               np.empty(0), .75 * self.radius)
        step -= (step @ axes.T) @ axes
        return np.stack([self.cosine * self.reference + self.radius *
                         _unit(self.radius * normal + scale * step, "retracted direction")
                         for scale in scales])
