from fractions import Fraction

import numpy as np
import pytest

from visuaml.compiler_lab.recurrent_line import Affine, RecurrentReLU, RegionLimitExceeded
from visuaml.compiler_lab.recurrent_period import LineClosureError, compile_closed_line_block
from visuaml.compiler_lab.recurrent_period_numpy import BatchedClosedLineBlock


def test_certifies_at_block_boundary_and_can_leave_domain_between_steps():
    cell = RecurrentReLU(((1, 1, 0),), (), ((),))
    line = (Affine(1, 0),)
    with pytest.raises(LineClosureError, match="interval"):
        compile_closed_line_block(cell, line, (1,))
    block = compile_closed_line_block(cell, line, (1, -1))
    assert block.readout(Fraction(1, 3)) == (Fraction(1, 3),)
    points = np.linspace(0., 1., 64)
    np.testing.assert_array_equal(BatchedClosedLineBlock(block)(points, 9), points[:, None])


def test_rejects_on_line_endpoints_that_hide_interior_off_line_drift():
    # The second state rises between endpoints and returns to zero at both ends.
    cell = RecurrentReLU(((1, 0, 0, 0), (1, 0, 0, 0)),
                         ((1, 0, 0, Fraction(-1, 2)),), ((0,), (-2,)))
    with pytest.raises(LineClosureError, match="state line"):
        compile_closed_line_block(cell, (Affine(1, 0), Affine(0, 0)), (0,))


def test_fold_reuses_small_block_at_depth_that_refuses_full_expansion():
    fold = RecurrentReLU(((2, 0, 0),), ((1, 0, Fraction(-1, 2)),), ((-4,),))
    line = (Affine(-1, 1),)
    with pytest.raises(RegionLimitExceeded):
        compile_closed_line_block(fold, line, (0,) * 8, max_regions=16)
    block = compile_closed_line_block(fold, line, (0,) * 4, max_regions=16)
    assert len(block.readout.regions) == 16
    assert block.lipschitz_bound == 16
    rng = np.random.default_rng(151)
    points = rng.integers(0, 2**40, 64) / 2**40
    states = 1. - points
    for _ in range(24):
        states = 2. * states - 4. * np.maximum(states - .5, 0.)
    assert len(np.unique(states)) > 32
    runtime = BatchedClosedLineBlock(block)
    with pytest.raises(ValueError, match="positive integer"):
        runtime(points, 0)
    np.testing.assert_array_equal(runtime(points, 6)[:, 0], states)
