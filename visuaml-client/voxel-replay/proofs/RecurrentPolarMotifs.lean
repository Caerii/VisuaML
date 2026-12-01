import Lean

namespace VisuaML

/-- A local one-step invariant applies to every iterate reachable from a
    state satisfying it. The state type and predicate may include an interval. -/
theorem rollout_invariant {State : Type} (valid : State → Prop) (state : Nat → State)
    (start : valid (state 0)) (step : ∀ n, valid (state n) → valid (state (n+1))) :
    ∀ n, valid (state n) := by
  intro n
  induction n with
  | zero => exact start
  | succ k induction => exact step k induction

/-- With unwrapped phase and equal initial phase, a fixed difference in
    the per-step increment accumulates linearly. -/
theorem cumulative_phase_bias (reference edited : Nat → Int) (d : Int)
    (start : edited 0 = reference 0)
    (step : ∀ n, edited (n+1) - edited n = reference (n+1) - reference n + d) :
    ∀ n, edited n - reference n = (Int.ofNat n) * d := by
  intro n
  induction n with
  | zero => simp [start]
  | succ k ih =>
    have increment := step k
    have nextError : edited (k+1) - reference (k+1) = edited k - reference k + d := by
      omega
    change edited (k+1) - reference (k+1) = ((k : Int) + 1) * d
    rw [nextError, ih, Int.add_mul, Int.one_mul]
    rfl

end VisuaML
