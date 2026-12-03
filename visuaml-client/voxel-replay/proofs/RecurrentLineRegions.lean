import Lean

namespace VisuaML

/-- An affine gate between two nonnegative endpoints stays nonnegative. -/
theorem affine_gate_nonnegative (s b l x r : Int) (low : l ≤ x) (high : x ≤ r)
    (atLow : 0 ≤ s*l+b) (atHigh : 0 ≤ s*r+b) : 0 ≤ s*x+b := by
  by_cases ascending : 0 ≤ s
  · have order := Int.mul_le_mul_of_nonneg_left low ascending
    omega
  · have descending : 0 ≤ -s := by omega
    have order := Int.mul_le_mul_of_nonneg_left high descending
    rw [Int.neg_mul, Int.neg_mul] at order
    omega

theorem affine_gate_nonpositive (s b l x r : Int) (low : l ≤ x) (high : x ≤ r)
    (atLow : s*l+b ≤ 0) (atHigh : s*r+b ≤ 0) : s*x+b ≤ 0 := by
  have left : 0 ≤ (-s)*l-b := by rw [Int.neg_mul]; omega
  have right : 0 ≤ (-s)*r-b := by rw [Int.neg_mul]; omega
  have middle := affine_gate_nonnegative (-s) (-b) l x r low high (by omega) (by omega)
  rw [Int.neg_mul] at middle
  omega

/-- If each interval has at most `maxChildren` pieces after splitting,
    the total number of new intervals is bounded by the number of old
    intervals times `maxChildren`. -/
theorem region_expansion_bound {α : Type} (split : α → List α) (regions : List α)
    (maxChildren : Nat) (bound : ∀ region, (split region).length ≤ maxChildren) :
    (regions.flatMap split).length ≤ maxChildren * regions.length := by
  induction regions with
  | nil => simp
  | cons first rest ih =>
    simp only [List.flatMap_cons, List.length_append, List.length_cons, Nat.mul_succ]
    have firstBound := bound first
    omega

def repeatRegionSplit {α : Type} (split : α → List α) : Nat → List α → List α
  | 0, regions => regions
  | n+1, regions => (repeatRegionSplit split n regions).flatMap split

theorem repeated_region_expansion_bound {α : Type} (split : α → List α) (regions : List α)
    (maxChildren : Nat) (bound : ∀ region, (split region).length ≤ maxChildren) (steps : Nat) :
    (repeatRegionSplit split steps regions).length ≤ maxChildren^steps * regions.length := by
  induction steps with
  | zero => simp [repeatRegionSplit]
  | succ n ih =>
    calc
      _ ≤ maxChildren * (repeatRegionSplit split n regions).length :=
        region_expansion_bound split _ maxChildren bound
      _ ≤ maxChildren * (maxChildren^n * regions.length) := Nat.mul_le_mul_left _ ih
      _ = _ := by rw [Nat.pow_succ]; ac_rfl

/-- Replacing a cut with its least representable ceiling preserves inclusion
for every representable query, even when multiple cuts have the same ceiling. -/
theorem representable_ceiling_preserves_cut
    (representable : Int → Prop) (cut ceiling query : Int)
    (above : cut ≤ ceiling) (query_ok : representable query)
    (least : ∀ x, representable x → cut ≤ x → ceiling ≤ x) :
    cut ≤ query ↔ ceiling ≤ query := by
  exact ⟨least query query_ok, Int.le_trans above⟩

/-- If a direct batch costs the compiled batch plus its saving, setup pays
back exactly when cumulative savings strictly exceed the setup cost. -/
theorem repeated_readout_break_even (setup batches recurrent compiled saving : Nat)
    (cost : recurrent = compiled + saving) :
    setup + batches * compiled < batches * recurrent ↔ setup < batches * saving := by
  rw [cost, Nat.mul_add]
  omega

end VisuaML
