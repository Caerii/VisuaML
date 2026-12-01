import Lean

namespace VisuaML

/-- The discriminant of a product of two affine real gates is a square.
    This proof checks the polynomial identity over integers. -/
theorem affine_product_discriminant (a b c d : Int) :
    (a*d + b*c)^2 - 4*(a*c)*(b*d) = (a*d - b*c)^2 := by
  grind

/-- Swapping the gates is invisible when both see the same state.
    Independent inputs expose the skew term unless the factors are proportional. -/
theorem swapped_gates (a b c d u v : Int) :
    (a+b*u)*(c+d*v) - (c+d*u)*(a+b*v) = (b*c-a*d)*(u-v) := by
  grind

/-- A shared input leaves no signal that could identify the swap. -/
theorem shared_gate_swap (a b c d x : Int) :
    (a+b*x)*(c+d*x) = (c+d*x)*(a+b*x) :=
  Int.mul_comm _ _

/-- Two predictions more than twice the measurement radius apart cannot both
    explain the same scalar measurement within that radius. -/
theorem separated_gate_predictions
    (p q measurement radius : Int)
    (far : q - p > 2*radius)
    (leftUpper : measurement - p ≤ radius) :
    q - measurement > radius := by
  omega

end VisuaML
