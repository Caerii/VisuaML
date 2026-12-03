import Lean

namespace VisuaML

def Rising {Input : Type} (related : Input → Input → Prop) (f : Input → Bool) : Prop :=
  ∀ x y, related x y → f x = true → f y = true

/-- If every positive row has a checked positive below it and every negative
    row has a checked negative above it, agreement extends everywhere. -/
theorem monotone_boundary_agrees {Input : Type}
    (related : Input → Input → Prop) (candidate actual : Input → Bool)
    (monotone : Rising related actual)
    (lower : ∀ x, candidate x = true →
      ∃ y, related y x ∧ candidate y = true ∧ actual y = candidate y)
    (upper : ∀ x, candidate x = false →
      ∃ y, related x y ∧ candidate y = false ∧ actual y = candidate y) :
    actual = candidate := by
  funext x
  cases candidateAt : candidate x
  · obtain ⟨y, relation, expected, agreed⟩ := upper x candidateAt
    cases actualAt : actual x
    · rfl
    · have contradiction := monotone x y relation actualAt
      rw [agreed, expected] at contradiction
      cases contradiction
  · obtain ⟨y, relation, expected, agreed⟩ := lower x candidateAt
    exact monotone y x relation (agreed.trans expected)

/-- A minimal positive can be changed to false without breaking monotonicity.
    Thus no exact agreement audit can omit that row in the unrestricted
    monotone class. -/
theorem minimal_positive_can_flip {Input : Type} [DecidableEq Input]
    (related : Input → Input → Prop) (candidate : Input → Bool) (point : Input)
    (monotone : Rising related candidate)
    (minimal : ∀ below, related below point → below ≠ point → candidate below = false) :
    Rising related (fun row => if row = point then false else candidate row) := by
  intro x y relation hx
  by_cases xAt : x = point
  · simp [xAt] at hx
  · have hxTrue : candidate x = true := by simpa [xAt] using hx
    by_cases yAt : y = point
    · subst y
      rw [minimal x relation xAt] at hxTrue
      cases hxTrue
    · simpa [yAt] using monotone x y relation hxTrue

/-- Dually, flipping a maximal negative preserves monotonicity. -/
theorem maximal_negative_can_flip {Input : Type} [DecidableEq Input]
    (related : Input → Input → Prop) (candidate : Input → Bool) (point : Input)
    (monotone : Rising related candidate)
    (maximal : ∀ above, related point above → above ≠ point → candidate above = true) :
    Rising related (fun row => if row = point then true else candidate row) := by
  intro x y relation hx
  by_cases yAt : y = point
  · simp [yAt]
  · by_cases xAt : x = point
    · subst x
      simpa [yAt] using maximal y relation yAt
    · have hxTrue : candidate x = true := by simpa [xAt] using hx
      simpa [yAt] using monotone x y relation hxTrue

end VisuaML
