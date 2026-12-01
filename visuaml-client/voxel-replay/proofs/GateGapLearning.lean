import Lean

namespace VisuaML

/-- The product of symmetric affine factors depends on the squared half-gap. -/
theorem product_in_squared_gap (x center gap : Int) :
    (x - center - gap) * (x - center + gap) =
      (x - center)^2 - gap^2 := by
  grind

/-- With an outer loss that depends on the gap through its square, the chain
    rule gives this factored gradient update. Other coordinates may change. -/
def halfGapStep (rate squaredGapGradient gap : Int) : Int :=
  gap - rate * (2 * gap * squaredGapGradient)

theorem half_gap_update_factors (rate gradient gap : Int) :
    halfGapStep rate gradient gap = gap * (1 - 2 * rate * gradient) := by
  unfold halfGapStep
  grind

/-- Exact symmetry survives any sequence of rates and outer gradients. -/
theorem zero_gap_persists (steps : List (Int × Int)) :
    steps.foldl (fun gap step => halfGapStep step.1 step.2 gap) 0 = 0 := by
  induction steps with
  | nil => rfl
  | cons step rest ih =>
    simp only [List.foldl_cons, halfGapStep, Int.mul_zero, Int.zero_mul, Int.sub_zero]
    exact ih

/-- Swapping independent gate inputs exposes a term linear in the signed gap.
    The shared-state product has no such term. -/
theorem independent_input_gap_contrast (u v center gap : Int) :
    (u - center - gap) * (v - center + gap) -
      (v - center - gap) * (u - center + gap) = 2 * gap * (u-v) := by
  grind

end VisuaML
