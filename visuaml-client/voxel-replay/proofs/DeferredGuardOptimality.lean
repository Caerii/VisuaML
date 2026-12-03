import Lean

namespace VisuaML

/-- If a relaxed optimum also satisfies every original guard, it attains
    the cost optimum of the full guarded problem. -/
theorem deferred_guard_optimum {Point : Type}
    (relaxed guarded : Point → Prop) (cost : Point → Int) (candidate : Point)
    (weakens : ∀ point, guarded point → relaxed point)
    (minimum : ∀ point, relaxed point → cost candidate ≤ cost point)
    (verified : guarded candidate) :
    guarded candidate ∧ ∀ point, guarded point → cost candidate ≤ cost point := by
  exact ⟨verified, fun point passes => minimum point (weakens point passes)⟩

/-- A relaxation whose cheapest point is over budget rules out every fully
    protected point, even if the deferred guards were never materialized. -/
theorem deferred_guard_budget_impossible {Point : Type}
    (relaxed guarded : Point → Prop) (cost : Point → Int) (floor budget : Int)
    (weakens : ∀ point, guarded point → relaxed point)
    (lower : ∀ point, relaxed point → floor ≤ cost point)
    (over : budget < floor) :
    ∀ point, guarded point → budget < cost point := by
  intro point passes
  exact Int.lt_of_lt_of_le over (lower point (weakens point passes))

end VisuaML
