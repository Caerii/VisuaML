import Lean

namespace VisuaML

def gatePositive (z : Int) : Int := if 0 ≤ z then z else 0

/-- The affine gate normal pulls back through a linear coordinate map.
    Integer coefficients also cover rational charts after clearing denominators. -/
theorem gate_margin_pullback (a b c d w v x y threshold : Int) :
    w*(a*x+b*y)+v*(c*x+d*y)-threshold =
      (a*w+c*v)*x+(b*w+d*v)*y-threshold := by
  congr 1
  simp only [Int.mul_add, Int.add_mul]
  ac_rfl

/-- Reversing a hinge can be absorbed by a linear skip term. -/
theorem reverse_hinge (z : Int) : gatePositive z - gatePositive (-z) = z := by
  by_cases positive : 0 ≤ z
  · by_cases zero : z = 0
    · subst z
      decide
    · have negative : ¬ 0 ≤ -z := by omega
      simp only [gatePositive, if_pos positive, if_neg negative, Int.sub_zero]
  · have opposite : 0 ≤ -z := by omega
    simp only [gatePositive, if_neg positive, if_pos opposite]
    omega

/-- Reversing a squared hinge uses a quadratic complement. -/
theorem squared_hinge_complement (z : Int) :
    gatePositive z * gatePositive z + gatePositive (-z) * gatePositive (-z) = z*z := by
  by_cases positive : 0 ≤ z
  · by_cases zero : z = 0
    · subst z
      decide
    · have negative : ¬ 0 ≤ -z := by omega
      simp only [gatePositive, if_pos positive, if_neg negative, Int.mul_zero, Int.add_zero]
  · have opposite : 0 ≤ -z := by omega
    simp only [gatePositive, if_neg positive, if_pos opposite, Int.zero_mul, Int.zero_add,
      Int.neg_mul, Int.mul_neg, Int.neg_neg]

end VisuaML
