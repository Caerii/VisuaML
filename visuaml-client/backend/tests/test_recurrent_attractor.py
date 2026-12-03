from fractions import Fraction as Q

import numpy as np
import pytest

from visuaml.compiler_lab.recurrent_attractor import AttractorRejected, certify_affine_attractor
from visuaml.compiler_lab.recurrent_attractor_numpy import BatchedAttractorReadout, GuardedAttractorReplay
from visuaml.compiler_lab.recurrent_line import RecurrentReLU


def test_weighted_box_handles_cross_coordinate_gain_above_one():
    cell = RecurrentReLU(((Q(1, 2), 2, 0, 0), (0, Q(1, 4), 0, 0)), (), ((), ()))
    fixed = certify_affine_attractor(cell, (0, 0), (0,))
    assert fixed.center == (0, 0)
    assert fixed.radii == (1, Q(2, 11))
    assert Q(1, 2) < fixed.gain < 1
    for x in (-1, 1):
        for y in (-fixed.radii[1], fixed.radii[1]):
            assert all(abs(value) <= width for value, width in zip(cell.step((x, y), 0), fixed.radii, strict=True))


def test_guarded_power_replays_outside_rows_and_preserves_order():
    # Outside y = 1 the first gate changes the transition.
    cell = RecurrentReLU(((Q(1, 2), 1, 0),), ((1, 0, -1),), ((Q(1, 4),),))
    fixed = certify_affine_attractor(cell, (0,), (1, -1))
    assert fixed.center == (-Q(2, 3),)
    readout = BatchedAttractorReadout(fixed, 3)
    samples = np.array([[-.6], [8.], [-.7]])
    assert readout.contains(samples).tolist() == [True, False, True]
    with pytest.raises(ValueError, match="outside"):
        readout(samples)
    seen = []

    def direct(points):
        seen.append(points.copy())
        result = []
        for point in points:
            state = (Q(float(point[0])),)
            for control in (1, -1) * 3:
                state = cell.step(state, control)
            result.append(state)
        return np.asarray(result, dtype=np.float64)

    expected = direct(samples)
    actual = readout(samples, fallback=direct)
    np.testing.assert_allclose(actual, expected, atol=1e-14, rtol=0)
    np.testing.assert_array_equal(seen[-1], [[8.]])


def test_changing_gates_and_expanding_cycles_are_rejected():
    boundary = RecurrentReLU(((Q(1, 2), 0, 0),), ((1, 0, 0),), ((Q(1, 4),),))
    with pytest.raises(AttractorRejected, match="positive box"):
        certify_affine_attractor(boundary, (.125,), (0,))
    expanding = RecurrentReLU(((2, 0, 0),), (), ((),))
    with pytest.raises(AttractorRejected, match="contracting"):
        certify_affine_attractor(expanding, (0,), (0,))
    tiny = RecurrentReLU(((Q(1, 2), 0, 0),), ((0, 0, 0),), ((1,),))
    assert certify_affine_attractor(tiny, (0,), (0,)).radii == (1,)


def test_checkpoint_replay_routes_inside_late_and_never_admitted_rows():
    # Exact affine contraction with a deliberately narrow certified box.
    cell = RecurrentReLU(((Q(1, 2), 0, 0),), (), ((),))
    fixed = certify_affine_attractor(cell, (0,), (0,), radius_cap=Q(1, 8))
    calls = []

    def native(points, periods):
        calls.append((len(points), periods))
        return points * 2.**(-periods)

    readout = GuardedAttractorReplay(fixed, 8, (0, 1, 2), native)
    states = np.array([[.5], [.0625], [16.], [.25], [0.]])
    np.testing.assert_array_equal(readout(states), states / 256.)
    assert calls == [(3, 1), (2, 1), (1, 6)]
    calls.clear()
    eventually_inside = states[[0, 1, 3, 4]]
    np.testing.assert_array_equal(readout(eventually_inside), eventually_inside / 256.)
    assert calls == [(2, 1), (1, 1)]
    assert readout(np.empty((0, 1))).shape == (0, 1)
    with pytest.raises(ValueError, match="increasing"):
        GuardedAttractorReplay(fixed, 8, (0, 3, 3), native)
