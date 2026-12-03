import numpy as np
import pytest

from visuaml.fast_weights.value_guard_geometry import FixedValueProjection, max_guarded_value_projection


def test_static_value_direction_matches_cosine_norm_and_guard():
    reference = np.array([1., 0., 0., 0.])
    guards = np.array([[.2, 1., 0., 0.], [0., 0., 0., 0.]])
    preference = np.array([.31, -.57, .72, .24])
    maximum = max_guarded_value_projection(reference, guards)
    np.testing.assert_allclose(maximum, 1 / np.sqrt(1.04))
    sphere = FixedValueProjection(reference, .8)
    result = sphere.guarded_direction(guards, preference)
    np.testing.assert_allclose(np.linalg.norm(result), 1.)
    np.testing.assert_allclose(result @ reference, .8)
    np.testing.assert_allclose(guards @ result, 0., atol=1e-15)
    with pytest.raises(ValueError, match="infeasible"):
        FixedValueProjection(reference, .99).guarded_direction(guards, preference)


def test_refinement_candidates_cancel_signed_residual_and_retain_both_budgets():
    reference = np.array([1., 0., 0., 0.])
    sphere = FixedValueProjection(reference, .8)
    point = np.array([.8, .6, 0., 0.])
    jac = np.array([[0., 0., 1., 0.], [0., 0., 0., 1.]])
    residual = np.array([.2, -.1])
    result = sphere.correction_candidates(point, jac, residual)
    np.testing.assert_allclose(np.linalg.norm(result, axis=1), 1.)
    np.testing.assert_allclose(result @ reference, np.full(3, .8))
    errors = np.linalg.norm(residual + (result - point) @ jac.T, axis=1)
    assert errors[0] < errors[1] < errors[2] < np.linalg.norm(residual)
