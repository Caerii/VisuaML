import Lean

namespace VisuaML

def sumChange (terms : List Int) : Int :=
  match terms with
  | [] => 0
  | x :: rest => x + sumChange rest

/-- A sum of lower bounds is a lower bound for the composed change. -/
theorem sum_change_lower
    (pairs : List (Int × Int))
    (h : ∀ x ∈ pairs, x.1 ≤ x.2) :
    sumChange (pairs.map Prod.fst) ≤ sumChange (pairs.map Prod.snd) := by
  induction pairs with
  | nil => simp [sumChange]
  | cons x rest ih =>
    have head := h x (by simp)
    have tail := ih (by intro y hy; exact h y (by simp [hy]))
    simp only [List.map_cons, sumChange]
    omega

/-- The clean margin and a verified lower bound preserve the intended winner. -/
theorem composed_guard_preserved (winner competitor lower change : Int)
    (h : lower ≤ change) (margin : 0 < winner - competitor + lower) :
    0 < winner - competitor + change := by omega

/-- Pairwise dominance is preserved if every competitor passes its bound. -/
theorem composed_guards_preserved {Class : Type}
    (old updated : Class → Int) (winner : Class) (lower : Class → Int)
    (bounds : ∀ r, r ≠ winner →
      lower r ≤ (updated winner - updated r) - (old winner - old r))
    (margin : ∀ r, r ≠ winner → 0 < old winner - old r + lower r) :
    ∀ r, r ≠ winner → updated r < updated winner := by
  intro r hr
  have h := bounds r hr
  have m := margin r hr
  omega

/-- If the paired state difference step is affine, adding the same background
    drive to both executions leaves the transported difference unchanged. -/
theorem shared_drive_cancels (a clean edited drive write : Int) :
    (a * (edited + write) + drive) - (a * clean + drive) =
      a * (edited - clean + write) := by
  simp only [Int.mul_add, Int.mul_sub]
  omega

/-- Paired affine recurrences separate transported state, operator drift, and drive drift. -/
theorem paired_affine_difference (clean changed cleanGain changedGain cleanDrive changedDrive : Int) :
    (changedGain * changed + changedDrive) - (cleanGain * clean + cleanDrive) =
      changedGain * (changed - clean) +
      (changedGain - cleanGain) * clean + (changedDrive - cleanDrive) := by
  simp only [Int.mul_sub, Int.sub_mul]
  omega

/-- A moving read address adds its own signed term on the changed state. -/
theorem paired_read_difference (clean changed cleanQuery changedQuery : Int) :
    changedQuery * changed - cleanQuery * clean =
      cleanQuery * (changed - clean) + (changedQuery - cleanQuery) * changed := by
  simp only [Int.mul_sub, Int.sub_mul]
  omega

/-- A later action can attain any earlier guarded gain when transport preserves
    the read, carries the guards, and stays inside the same budget. -/
theorem transport_budgeted_margin {Early Late : Type}
    (transport : Early → Late)
    (earlyCost : Early → Int) (lateCost : Late → Int)
    (earlyMargin : Early → Int) (lateMargin : Late → Int)
    (earlyGuard : Early → Prop) (lateGuard : Late → Prop)
    (nonexpansive : ∀ edit, lateCost (transport edit) ≤ earlyCost edit)
    (sameRead : ∀ edit, lateMargin (transport edit) = earlyMargin edit)
    (carryGuards : ∀ edit, earlyGuard edit → lateGuard (transport edit))
    (budget goalMargin : Int)
    (feasible : ∃ edit, earlyCost edit ≤ budget ∧ earlyGuard edit ∧ goalMargin ≤ earlyMargin edit) :
    ∃ edit, lateCost edit ≤ budget ∧ lateGuard edit ∧ goalMargin ≤ lateMargin edit := by
  obtain ⟨edit, dose, guard, achieves⟩ := feasible
  refine ⟨transport edit, Int.le_trans (nonexpansive edit) dose, carryGuards edit guard, ?_⟩
  rw [sameRead edit]
  exact achieves

end VisuaML
