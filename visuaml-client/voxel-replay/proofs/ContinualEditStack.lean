import Lean

namespace VisuaML

/-- Execute the chosen edits in order. A disabled edit returns its input directly. -/
def applyEditStack {State : Type u}
    (edits : List (Bool × (State → State))) (state : State) : State :=
  edits.foldl (fun h (enabled, edit) => if enabled then edit h else h) state

/-- Exact preservation is a consequence of abstention, for any downstream readout. -/
theorem inactive_edit_stack_preserves
    {State : Type u} {Output : Type v} (decode : State → Output)
    (edits : List (Bool × (State → State))) (state : State)
    (inactive : ∀ entry ∈ edits, entry.1 = false) :
    decode (applyEditStack edits state) = decode state := by
  induction edits generalizing state with
  | nil => rfl
  | cons first rest ih =>
    have firstOff := inactive first (by simp)
    have restOff : ∀ entry ∈ rest, entry.1 = false :=
      fun entry present => inactive entry (by simp [present])
    simpa [applyEditStack, List.foldl, firstOff] using ih state restOff

/-- Appending an inactive suffix preserves an already edited computation. -/
theorem inactive_enrollment_retains_previous_stack
    {State : Type u} {Output : Type v} (decode : State → Output)
    (prior added : List (Bool × (State → State))) (state : State)
    (inactive : ∀ entry ∈ added, entry.1 = false) :
    decode (applyEditStack (prior ++ added) state) =
      decode (applyEditStack prior state) := by
  simpa [applyEditStack, List.foldl_append] using
    inactive_edit_stack_preserves decode added (applyEditStack prior state) inactive

/-- State-dependent edits need not commute when both are enabled. -/
theorem active_edits_can_depend_on_order :
    applyEditStack [(true, fun n : Nat => n + 1), (true, fun n => 2 * n)] 3 ≠
      applyEditStack [(true, fun n : Nat => 2 * n), (true, fun n => n + 1)] 3 := by
  decide

end VisuaML
