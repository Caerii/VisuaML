import Lean

namespace VisuaML

/-- With two edit directions, the adjugate coefficients give the requested
    first response after dividing by the nonzero determinant. The statement
    is cross-multiplied so it is valid over integer coordinates. -/
theorem pair_first_response (a b c d x y : Int) :
    a * (d * x - b * y) + b * (a * y - c * x) = (a * d - b * c) * x := by
  grind

theorem pair_second_response (a b c d x y : Int) :
    c * (d * x - b * y) + d * (a * y - c * x) = (a * d - b * c) * y := by
  grind

/-- Any combination of two directions invisible to a linear guard stays
    invisible, including after a uniform cap on both coefficients. -/
theorem pair_guard_invariant (a b u v : Int) (ha : a = 0) (hb : b = 0) :
    a * u + b * v = 0 := by
  simp [ha, hb]

end VisuaML
