import numpy as np
import pytest

from visuaml.fast_weights.delta_read_program import compile_delta_reads
from visuaml.fast_weights.retention import gated_delta_scan


def test_affine_read_program_matches_forward_rollout_with_duplicates_and_reset():
    rng = np.random.default_rng(175)
    keys = rng.normal(size=(7, 5))
    keys /= np.linalg.norm(keys, axis=1, keepdims=True)
    values = rng.normal(size=(7, 3))
    queries = rng.normal(size=(6, 5))
    steps = np.array([7, 0, 5, 2, 5, 3])
    decays = [.8, 1., .7, 0., .9, .6, 1.]
    betas = [.2, 1., .4, .8, .1, .4, .7]
    program = compile_delta_reads(keys, values, queries, steps, decays, betas)
    memories = rng.normal(size=(4, 5, 3))
    expected = []
    for state in memories:
        _, trail = gated_delta_scan(state, keys, values, decays, betas, return_trace=True)
        timeline = np.concatenate(([state], trail))
        expected.append(np.einsum("rq,rqv->rv", queries, timeline[steps]))
    np.testing.assert_allclose(program.evaluate(memories), expected, atol=1e-14, rtol=0)
    np.testing.assert_array_equal(program.influence[[0, 2, 4]], np.zeros((3, 5)))
    left, right = rng.normal(size=(4, 5, 2)), rng.normal(size=(4, 2, 3))
    shifted = program.evaluate(memories + left @ right) - program.evaluate(memories)
    np.testing.assert_allclose(program.edit_shift(left, right), shifted, atol=1e-14, rtol=0)


def test_zero_step_reads_and_invalid_indices():
    program = compile_delta_reads(np.empty((0, 2)), np.empty((0, 3)), [[1, 0]], [0])
    np.testing.assert_array_equal(program.evaluate(np.arange(6).reshape(2, 3)), [[0., 1., 2.]])
    with pytest.raises(ValueError, match="integer read step"):
        compile_delta_reads([[1, 0]], [[1, 2]], [[1, 0]], [.5])
    with pytest.raises(ValueError, match="compatible"):
        program.edit_shift([[1.], [2.]], [[1., 2.]])


def test_key_pullback_matches_downstream_contractions_of_factored_edits():
    rng = np.random.default_rng(17513)
    program = compile_delta_reads(rng.random((4, 5)), rng.normal(size=(4, 3)),
                                  rng.normal(size=(4, 5)), [4, 1, 3, 0], .75, .2)
    gradient = rng.normal(size=(2, 6, 4, 3))
    key, value = rng.normal(size=5), rng.normal(size=3)
    shift = program.edit_shift(key[:, None], value[None, :])
    expected = np.sum(gradient * shift, axis=(-1, -2))
    np.testing.assert_allclose(program.pullback_edit_key(gradient, value) @ key, expected, atol=1e-14, rtol=0)
    np.testing.assert_allclose(program.pullback_edit_value(gradient, key) @ value, expected, atol=1e-14, rtol=0)
    with pytest.raises(ValueError, match="value vector"):
        program.pullback_edit_key(gradient, value[:, None])
