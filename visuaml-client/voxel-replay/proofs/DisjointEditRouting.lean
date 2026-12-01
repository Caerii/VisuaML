import Lean

namespace VisuaML

/-- Installing an edit leaves every other fixed route unchanged. -/
theorem update_different_route
    {Key : Type u} {Value : Type v} [DecidableEq Key]
    (bank : Key → Value) (key queried : Key) (value : Value)
    (different : queried ≠ key) :
    (if queried = key then value else bank queried) = bank queried := by
  simp [different]

/-- A frozen classifier picks at most one route. Distinct edits commute
    at the lookup layer even when their payloads conflict. -/
theorem disjoint_route_updates_commute
    {Key : Type u} {Value : Type v} [DecidableEq Key]
    (bank : Key → Value) (a b queried : Key) (p q : Value)
    (different : a ≠ b) :
    (if queried = a then p else if queried = b then q else bank queried) =
      (if queried = b then q else if queried = a then p else bank queried) := by
  by_cases left : queried = a
  · subst queried
    simp [different]
  · simp [left]

end VisuaML

namespace VisuaML

/-- Any deterministic router using only a feature representation fails on at
    least one of two inputs with identical features and different targets. -/
theorem feature_collision_prevents_perfect_routing
    {Prompt : Type u} {Feature : Type v} {Label : Type w}
    (features : Prompt → Feature) (route : Feature → Label)
    (a b : Prompt) (desiredA desiredB : Label)
    (collision : features a = features b) (different : desiredA ≠ desiredB) :
    ¬ (route (features a) = desiredA ∧ route (features b) = desiredB) := by
  rintro ⟨correctA, correctB⟩
  exact different (correctA.symm.trans ((congrArg route collision).trans correctB))

end VisuaML
