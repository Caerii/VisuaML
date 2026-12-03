import Lean

namespace VisuaML

def combineAnchorPairs : List (Int × (Int × Int)) → Int × Int
  | [] => (0, 0)
  | (weight, (x, y)) :: rest =>
      let next := combineAnchorPairs rest
      (weight*x + next.1, weight*y + next.2)

/-- Applying a fixed gate score commutes with taking any weighted linear
    combination of paired observations. This is the output-linearity
    used when a shared least-squares solve estimates just one score. -/
theorem weighted_anchor_gate_commutes (a b : Int) (observations : List (Int × (Int × Int))) :
    a*(combineAnchorPairs observations).1 + b*(combineAnchorPairs observations).2 =
      (observations.map (fun (weight, (x, y)) => weight * (a*x+b*y))).sum := by
  induction observations with
  | nil => simp [combineAnchorPairs]
  | cons next rest ih =>
    rcases next with ⟨w, x, y⟩
    simp only [combineAnchorPairs, List.map_cons, List.sum_cons]
    rw [← ih]
    simp only [Int.mul_add]
    ac_rfl

/-- Repeated anchors on a line do not identify a covector's invisible
    component. Two scores can agree at all observed pairs and disagree
    on an off-support state. -/
theorem thin_anchors_do_not_identify_gate (anchors : List (Int × Int))
    (onAxis : ∀ p ∈ anchors, p.2 = 0) (a b : Int) :
    ∃ c : Int, (∀ p ∈ anchors, a*p.1+b*p.2 = a*p.1+c*p.2) ∧
      a*0+b*1 ≠ a*0+c*1 := by
  refine ⟨b+1, ?_, by omega⟩
  intro p member
  simp [onAxis p member]

/-- A score with a deterministic error envelope certifies a gate side
    when its predicted margin clears that envelope. -/
theorem gate_sign_with_error_budget (estimate actual budget : Int)
    (lower : estimate-budget ≤ actual) (upper : actual ≤ estimate+budget) :
    (budget < estimate → 0 < actual) ∧ (estimate < -budget → actual < 0) := by
  omega

/-- Centered scatter update along any fixed scalar projection, with all
    denominators cleared. The added term is a square of the new
    observation's displacement from the previous mean. -/
theorem centered_scatter_update (n total squareSum next : Int) :
    n*((n+1)*(squareSum+next*next) - (total+next)*(total+next)) =
      (n+1)*(n*squareSum-total*total) + (n*next-total)*(n*next-total) := by
  grind

end VisuaML
