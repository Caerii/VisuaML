import Lean

namespace VisuaML

/-- Clearing denominators gives the even/odd decomposition of paired error.
    The same polynomial identity holds for real predictions and targets. -/
theorem paired_squared_error (e f : Int) :
    2 * (e*e + f*f) = (e+f)*(e+f) + (e-f)*(e-f) := by
  simp only [Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  omega

/-- A reflection-equivariant output has the same value after alignment.
    Its paired error must include the difference between the aligned targets. -/
theorem reflection_error_floor (prediction target reflectedTarget : Int) :
    (reflectedTarget-target)*(reflectedTarget-target) ≤
      2 * ((prediction-target)*(prediction-target) +
           (prediction-reflectedTarget)*(prediction-reflectedTarget)) := by
  have difference : (prediction-target) - (prediction-reflectedTarget) =
      reflectedTarget-target := by omega
  have identity := paired_squared_error (prediction-target) (prediction-reflectedTarget)
  rw [difference] at identity
  have nonneg := Int.sq_nonneg ((prediction-target) + (prediction-reflectedTarget))
  simp only [Int.pow_succ, Int.pow_zero, Int.one_mul] at nonneg
  omega

/-- Each sector contributes an independent squared error on a reflection pair. -/
def componentPairLoss (evenError oddError : Int) : Int :=
  (evenError + oddError) * (evenError + oddError) +
  (evenError - oddError) * (evenError - oddError)

theorem component_pair_loss (evenError oddError : Int) :
    componentPairLoss evenError oddError =
      2 * (evenError * evenError + oddError * oddError) :=
  (paired_squared_error evenError oddError).symm

/-- Changing one sector's error leaves finite differences in the other
    sector independent. This is the denominator-free scalar identity behind
    zero cross-derivatives for separate differentiable parameter sets. -/
theorem component_update_isolation (evenBefore evenAfter oddBefore oddAfter : Int) :
    componentPairLoss evenAfter oddBefore - componentPairLoss evenBefore oddBefore =
      componentPairLoss evenAfter oddAfter - componentPairLoss evenBefore oddAfter := by
  simp only [component_pair_loss]
  omega

end VisuaML
