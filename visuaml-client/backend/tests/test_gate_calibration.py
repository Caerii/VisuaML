from fractions import Fraction

import numpy as np
import pytest

from visuaml.fast_weights.gate_calibration import conformal_gate_cutoff, wrong_branch_margin


def test_cutoff_accounts_for_the_unseen_calibration_unit():
    assert conformal_gate_cutoff(range(9), Fraction(1, 10)) == 8.
    assert np.isinf(conformal_gate_cutoff(range(8), Fraction(1, 10)))
    assert conformal_gate_cutoff(range(19), Fraction(1, 10)) == 17.


def test_wrong_branch_scores_reduce_over_each_episode_before_calibration():
    estimates = [[.1, -.4, .5], [-.03, -.02, 0.]]
    truth = [[True, True, True], [True, False, True]]
    scores = wrong_branch_margin(estimates, truth)
    np.testing.assert_array_equal(scores, [[0., .4, 0.], [.03, 0., 0.]])
    assert conformal_gate_cutoff(scores.max(axis=1), .5) == .4


def test_reject_nonfinite_calibration_and_implicit_label_casts():
    with pytest.raises(ValueError, match="finite"):
        conformal_gate_cutoff([0., np.nan])
    with pytest.raises(ValueError, match="boolean"):
        wrong_branch_margin([-.1], [1])
    with pytest.raises(ValueError, match="strictly"):
        conformal_gate_cutoff([.1], 0.)
