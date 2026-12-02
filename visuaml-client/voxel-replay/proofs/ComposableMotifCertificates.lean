import Lean

namespace VisuaML

/-- The supplied predicate verifies the actual consumed and emitted values at the step. -/
def checkTrace {α : Type} (verify : Nat → α → α → Bool) :
    Nat → α → List α → Bool
  | _, _, [] => true
  | i, x, y :: rest => verify i x y && checkTrace verify (i + 1) y rest

/-- Semantic evidence is indexed by the start value and actual sequence of next values. -/
def TraceValid {α : Type} (rel : Nat → α → α → Prop) :
    Nat → α → List α → Prop
  | _, _, [] => True
  | i, x, y :: rest => rel i x y ∧ TraceValid rel (i + 1) y rest

theorem accepted_trace_valid {α : Type}
    (check : Nat → α → α → Bool) (rel : Nat → α → α → Prop)
    (sound : ∀ i x y, check i x y = true → rel i x y)
    (i : Nat) (x : α) (ys : List α) (h : checkTrace check i x ys = true) :
    TraceValid rel i x ys := by
  induction ys generalizing i x with
  | nil => simp [TraceValid]
  | cons y tail ih =>
    have parts : check i x y = true ∧ checkTrace check (i + 1) y tail = true := by
      simpa [checkTrace, Bool.and_eq_true] using h
    exact ⟨sound i x y parts.1, ih (i + 1) y parts.2⟩

/-- A cached independent branch keeps its certificate when its input is unchanged. -/
theorem reuse_independent_certificate {α : Type} (rel : α → α → Prop)
    (oldInput newInput cachedOutput : α)
    (unchanged : newInput = oldInput) (cert : rel oldInput cachedOutput) :
    rel newInput cachedOutput := by simpa [unchanged] using cert

end VisuaML
