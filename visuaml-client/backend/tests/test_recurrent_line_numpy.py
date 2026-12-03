from fractions import Fraction
from math import nextafter

import numpy as np
import pytest

from visuaml.compiler_lab.recurrent_line import Affine, LineRestriction, RecurrentReLU, Region, restrict_schedule
from visuaml.compiler_lab.recurrent_line_numpy import BatchedLineReadout


def test_batched_readout_matches_exact_fold_at_and_around_every_boundary():
    cell = RecurrentReLU(((2, 0, 0),), ((1, 0, Fraction(-1, 2)),), ((-4,),))
    exact = restrict_schedule(cell, (Affine(1, 0),), (0,) * 5)
    readout = BatchedLineReadout(exact)
    boundaries = np.arange(1, 32) / 32
    points = np.array([np.nextafter(boundaries, 0), boundaries, np.nextafter(boundaries, 1)])
    expected = np.asarray([exact(Fraction(float(t))) for t in points.ravel()], dtype=np.float64).reshape(3, 31, 1)
    np.testing.assert_array_equal(readout(points), expected)
    assert readout(.5).shape == (1,)
    assert readout([]).shape == (0, 1)


def test_float_interval_bounds_round_inward():
    # Each rational endpoint rounds to a floating value outside the interval.
    lo = Fraction(1) + Fraction(1, 2**54)
    hi = Fraction(2) - Fraction(1, 2**54)
    result = BatchedLineReadout(LineRestriction((Region(lo, hi, (Affine(1, 0),)),), ()))
    np.testing.assert_array_equal(result([nextafter(1., 2.), nextafter(2., 1.)]),
                                  [[nextafter(1., 2.)], [nextafter(2., 1.)]])
    for bad in (1., 2., np.nan, np.inf):
        with pytest.raises(ValueError, match="finite and inside"):
            result([bad])
    thin = LineRestriction((Region(lo, lo + Fraction(1, 2**54), (Affine(1, 0),)),), ())
    with pytest.raises(ValueError, match="no float64"):
        BatchedLineReadout(thin)


def test_exact_cut_selection_when_multiple_rational_cuts_round_to_same_float():
    # Distinct affine values expose the selected interval in this lookup fixture.
    a = Fraction(1) + Fraction(1, 2**55)
    b = Fraction(1) + Fraction(1, 2**54)
    maps = (Region(0, a, (Affine(0, 11),)), Region(a, b, (Affine(0, 22),)),
            Region(b, 2, (Affine(0, 33),)))
    result = BatchedLineReadout(LineRestriction(maps, ()))
    np.testing.assert_array_equal(result([1., nextafter(1., 2.)]), [[11.], [33.]])
