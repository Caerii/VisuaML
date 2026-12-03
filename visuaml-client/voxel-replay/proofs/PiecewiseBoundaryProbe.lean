import Lean

namespace VisuaML

def hinge (z : Int) : Int := if 0 ≤ z then z else 0

/-- For the scalar hinge, a symmetric second difference measures exactly
    how far the stencil crosses the threshold. -/
theorem hinge_second_difference (z step : Int) (nonnegative : 0 ≤ step) :
    hinge (z + step) + hinge (z - step) - 2 * hinge z =
      hinge (step - (if 0 ≤ z then z else -z)) := by
  by_cases side : 0 ≤ z
  · simp only [hinge, if_pos side]
    repeat' split <;> omega
  · simp only [hinge, if_neg side]
    repeat' split <;> omega

/-- The affine term cancels at every center. At the threshold, the residual
    is proportional to the radius rather than its square. -/
theorem centered_affine_hinge (offset slope jump step : Int) (nonnegative : 0 ≤ step) :
    (offset + slope * step + jump * hinge step) +
      (offset + slope * (-step) + jump * hinge (-step)) -
      2 * (offset + jump * hinge 0) = jump * step := by
  by_cases zero : step = 0
  · subst step
    simp [hinge] <;> omega
  · have neg : ¬ step ≤ 0 := by omega
    simp [hinge, nonnegative, neg, Int.mul_neg] <;> omega

/-- A squared hinge retains a second-order jump at the threshold. -/
theorem centered_squared_hinge (step : Int) (nonnegative : 0 ≤ step) :
    hinge (2*step) * hinge (2*step) - 2 * (hinge step * hinge step) -
      hinge (-(2*step)) * hinge (-(2*step)) + 2 * (hinge (-step) * hinge (-step)) =
    2 * (step*step) := by
  by_cases zero : step = 0
  · subst step
    decide
  · have positiveOuter : 0 ≤ 2*step := by omega
    have negativeOuter : ¬ 0 ≤ -(2*step) := by omega
    have negativeInner : ¬ 0 ≤ -step := by omega
    simp only [hinge, if_pos positiveOuter, if_pos nonnegative,
      if_neg negativeOuter, if_neg negativeInner, Int.mul_zero, Int.sub_zero, Int.add_zero]
    have outerSquare : (2*step)*(2*step) = 4*(step*step) := by
      calc
        _ = (2*2)*(step*step) := by ac_rfl
        _ = _ := rfl
    rw [outerSquare]
    omega

/-- Bounds for additive error in the three readings of a second difference. -/
theorem second_difference_error (bound left middle right : Int)
    (loLeft : -bound ≤ left) (hiLeft : left ≤ bound)
    (loMiddle : -bound ≤ middle) (hiMiddle : middle ≤ bound)
    (loRight : -bound ≤ right) (hiRight : right ≤ bound) :
    -(4 * bound) ≤ left + right - 2 * middle ∧ left + right - 2 * middle ≤ 4 * bound := by
  omega

/-- Error when contrasting the two one-sided second differences. The center
    cancels, leaving two unit weights and two double weights. -/
theorem contrast_second_difference_error (bound outerL innerL innerR outerR : Int)
    (loA : -bound ≤ outerL) (hiA : outerL ≤ bound)
    (loB : -bound ≤ innerL) (hiB : innerL ≤ bound)
    (loC : -bound ≤ innerR) (hiC : innerR ≤ bound)
    (loD : -bound ≤ outerR) (hiD : outerR ≤ bound) :
    -(6 * bound) ≤ outerR - 2 * innerR - outerL + 2 * innerL ∧
      outerR - 2 * innerR - outerL + 2 * innerL ≤ 6 * bound := by
  omega

/-- One observation can be consistent with both predictions when their
    uncertainty intervals overlap. -/
theorem shared_bounded_observation (a b bound : Int)
    (nearA : a - b ≤ 2*bound) (nearB : b - a ≤ 2*bound) :
    ∃ observed : Int, a - bound ≤ observed ∧ observed ≤ a + bound ∧
                      b - bound ≤ observed ∧ observed ≤ b + bound := by
  by_cases order : a ≤ b
  · exact ⟨b - bound, by omega⟩
  · exact ⟨a - bound, by omega⟩

end VisuaML
