import Lean

namespace VisuaML

/-- An unqueried row can conceal a disagreement for any Boolean candidate.
    This does not depend on the choice of earlier queries or their order. -/
theorem partial_audit_hides_error {Input : Type} [DecidableEq Input]
    (candidate : Input → Bool) (checked : List Input)
    (unseen : Input) (omitted : unseen ∉ checked) :
    ∃ actual : Input → Bool,
      (∀ row ∈ checked, actual row = candidate row) ∧
      actual unseen ≠ candidate unseen := by
  refine ⟨fun row => if row = unseen then !(candidate row) else candidate row, ?_, ?_⟩
  · intro row member
    have distinct : row ≠ unseen := by
      intro equal
      exact omitted (equal ▸ member)
    simp [distinct]
  · cases answer : candidate unseen <;> simp [answer]

/-- Coverage gives the converse. Every possible current row was checked. -/
theorem covering_audit_agrees {Input : Type}
    (candidate actual : Input → Bool) (checked : List Input)
    (coverage : ∀ row, row ∈ checked)
    (confirmed : ∀ row ∈ checked, actual row = candidate row) :
    actual = candidate := by
  funext row
  exact confirmed row (coverage row)

end VisuaML
