from fractions import Fraction as Q

import pytest

from visuaml.compiler_lab.recurrent_line import Affine, RecurrentReLU, RegionLimitExceeded, restrict_schedule


def test_hidden_branch_creates_a_later_output_boundary():
    cell = RecurrentReLU(((1, 0, 0, 0), (0, 0, 0, 0)),
                         ((1, 0, 0, Q(-1, 2)), (0, 1, 0, Q(-1, 8)), (2, 0, 0, -1), (0, 0, 0, 0)),
                         ((0, 1, 0, 0), (1, 0, 0, 0)))
    line = (Affine(1, 0), Affine(0, 0))
    result = restrict_schedule(cell, line, (0, 0))
    assert [x.output_regions for x in result.counts] == [2, 3]
    assert [region.lower for region in result.regions] == [0, Q(1, 2), Q(5, 8)]
    assert result(Q(3, 4)) == (Q(7, 8), Q(1, 4))
    assert result(Q(5, 8)) == (Q(5, 8), Q(1, 8))
    assert result(1) == (Q(11, 8), Q(1, 2))


def test_unused_gate_regions_coalesce_but_still_count_toward_expansion_budget():
    cell = RecurrentReLU(((1, 0, 0),), ((1, 0, Q(-1, 2)),), ((0,),))
    line = (Affine(1, 0),)
    result = restrict_schedule(cell, line, (0, 0))
    assert [(x.gate_regions, x.output_regions) for x in result.counts] == [(2, 1), (2, 1)]
    assert result(Q(3, 7)) == (Q(3, 7),)
    with pytest.raises(RegionLimitExceeded) as err:
        restrict_schedule(cell, line, (0, 0), max_regions=1)
    assert err.value.step == 1


def test_restrict_to_empty_schedule_and_reject_outside_queries():
    cell = RecurrentReLU(((1, 0, 0),), (), ((),))
    result = restrict_schedule(cell, (Affine(-2, 1),), (), lower=-1, upper=2)
    assert result(-1) == (3,)
    assert result(2) == (-3,)
    with pytest.raises(ValueError, match="outside"):
        result(Q(21, 10))
