import Lean

namespace VisuaML

/-- Opposing fractional changes cancel their first-order terms. The same
    polynomial identity applies to the two activations of a gated MLP. -/
theorem balanced_product_change (a b t : Int) :
    (a*(1+t))*(b*(1-t)) - a*b = -(t^2*(a*b)) := by
  grind

/-- Exchanging the two multipliers leaves the product invariant. -/
theorem balanced_swap (a b t : Int) :
    (a*(1+t))*(b*(1-t)) = (a*(1-t))*(b*(1+t)) := by
  grind

/-- The two-sided interaction excludes the two individual responses. -/
theorem product_mixed_difference (a b da db : Int) :
    (a+da)*(b+db) - (a+da)*b - a*(b+db) + a*b = da*db := by
  grind

/-- Clearing denominators in the scales n/d and d/n leaves this identity. -/
theorem reciprocal_product_cleared (a b numerator denominator : Int) :
    (numerator*a)*(denominator*b) = (numerator*denominator)*(a*b) := by
  ac_rfl

end VisuaML
