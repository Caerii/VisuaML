"""Recover the Euclidean chart of a hidden planar rotation-dilation."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PlanarGeometry:
    metric: np.ndarray
    chart: np.ndarray
    inverse: np.ndarray
    angular_component: float
    residual: float


def planar_geometry(jacobian):
    """Return the determinant-one invariant metric of a real complex pair.

    The input is a local 2x2 derivative. A real-spectrum derivative has no
    rotational metric determined by this construction.
    """
    derivative = np.asarray(jacobian, dtype=np.float64)
    if derivative.shape != (2, 2) or not np.isfinite(derivative).all():
        raise ValueError("expected a finite planar derivative")
    identity = np.eye(2)
    scale = np.trace(derivative) / 2
    center = derivative - scale*identity
    det = np.linalg.det(center)
    floor = np.finfo(np.float64).eps * np.linalg.norm(center)**2
    if det <= floor:
        return None
    angular = np.sqrt(det)
    structure = center/angular
    metric = identity + structure.T @ structure
    metric /= np.sqrt(np.linalg.det(metric))
    values, axes = np.linalg.eigh(metric)
    chart = (axes * np.sqrt(values)) @ axes.T
    inverse = (axes / np.sqrt(values)) @ axes.T
    residual = np.linalg.norm(derivative.T @ metric @ derivative - (scale**2+det)*metric)
    return PlanarGeometry(metric, chart, inverse, float(angular), float(residual))


def centered_jacobian(read, step):
    """Estimate a planar derivative at zero using two symmetric scales."""
    if not np.isfinite(step) or step <= 0:
        raise ValueError("expected a positive finite probe scale")
    basis = step*np.eye(2)
    points = np.concatenate((basis, -basis, basis/2, -basis/2))
    sampled = np.asarray(read(points), dtype=np.float64)
    if sampled.shape != (8, 2) or not np.isfinite(sampled).all():
        raise ValueError("expected a finite planar reading per probe")
    coarse = (sampled[:2]-sampled[2:4]).T/(2*step)
    fine = (sampled[4:6]-sampled[6:]).T/step
    return (4*fine - coarse)/3
