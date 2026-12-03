import Lean

namespace VisuaML

/-- A rational gain with numerator no larger than its positive denominator
preserves a radius bound in the same error unit. -/
theorem rational_gain_preserves_radius (numerator denominator radius before after : Nat)
    (positive : 0 < denominator) (gain : numerator ≤ denominator)
    (start : before ≤ radius) (step : denominator * after ≤ numerator * before) :
    after ≤ radius := by
  have bounded := calc
    denominator * after ≤ numerator * before := step
    _ ≤ numerator * radius := Nat.mul_le_mul_left _ start
    _ ≤ denominator * radius := Nat.mul_le_mul_right _ gain
  exact Nat.le_of_mul_le_mul_left bounded positive

/-- Repeated certified contraction bounds the error of returning the fixed point.
The inequality clears denominators and holds in any common integer error unit. -/
theorem rational_gain_power (error : Nat → Nat) (num den steps : Nat)
    (step : ∀ k, den * error (k+1) ≤ num * error k) :
    error steps * den^steps ≤ error 0 * num^steps := by
  induction steps with
  | zero => simp
  | succ k ih =>
    calc
      error (k+1) * den^(k+1) = (den * error (k+1)) * den^k := by rw [Nat.pow_succ]; ac_rfl
      _ ≤ (num * error k) * den^k := Nat.mul_le_mul_right _ (step k)
      _ = num * (error k * den^k) := by ac_rfl
      _ ≤ num * (error 0 * num^k) := Nat.mul_le_mul_left _ ih
      _ = error 0 * num^(k+1) := by rw [Nat.pow_succ]; ac_rfl

end VisuaML
