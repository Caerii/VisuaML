import Lean

namespace VisuaML

def replayPeriods (step : α → α) : Nat → α → α
  | 0, state => state
  | n+1, state => replayPeriods step n (step state)

theorem replayPeriods_prefix (step : α → α) (early tail : Nat) (state : α) :
    replayPeriods step (early + tail) state =
      replayPeriods step tail (replayPeriods step early state) := by
  induction early generalizing state with
  | zero => simp [replayPeriods]
  | succ n ih => rw [Nat.succ_add]; exact ih (step state)

/-- A checkpoint can replace the remaining work if the state reached by
native replay satisfies the suffix admission predicate. -/
theorem guarded_suffix_replacement
    (step : α → α) (jump : Nat → α → α) (admitted : α → Prop)
    (valid : ∀ n state, admitted state → jump n state = replayPeriods step n state)
    (early tail : Nat) (state : α) (hit : admitted (replayPeriods step early state)) :
    jump tail (replayPeriods step early state) = replayPeriods step (early + tail) state := by
  rw [valid tail _ hit, replayPeriods_prefix]

/-- Each row pays at most the full replay cost if it stops at admission. -/
theorem guarded_native_work_bound (prefixCounts : List Nat) (horizon : Nat)
    (within : ∀ n ∈ prefixCounts, n ≤ horizon) :
    prefixCounts.sum ≤ prefixCounts.length * horizon := by
  induction prefixCounts with
  | nil => simp
  | cons n tail ih =>
    have first := within n (List.mem_cons_self ..)
    have rest := ih (fun value member => within value (List.mem_cons_of_mem _ member))
    simp only [List.sum_cons, List.length_cons, Nat.succ_mul]
    omega

end VisuaML
