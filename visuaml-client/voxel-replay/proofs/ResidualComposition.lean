import Lean

namespace VisuaML

abbrev ResidualRows := List (Int × Int)

def residualEnergy (read : Int × Int → Int) : ResidualRows → Int
  | [] => 0
  | row :: rest => read row * read row + residualEnergy read rest

def residualCross : ResidualRows → Int
  | [] => 0
  | row :: rest => row.1 * row.2 + residualCross rest

/-- Expansion of the remaining error after subtracting a fitted contribution. -/
theorem residual_energy_difference (rows : ResidualRows) :
    residualEnergy (fun row => row.1 - row.2) rows + 2 * residualCross rows =
      residualEnergy Prod.fst rows + residualEnergy Prod.snd rows := by
  induction rows with
  | nil => simp [residualEnergy, residualCross]
  | cons row rest ih =>
    obtain ⟨a, b⟩ := row
    simp only [residualEnergy, residualCross, Int.sub_mul, Int.mul_sub, Int.mul_add] at *
    rw [Int.mul_comm b a]
    omega

/-- If the fitted correction is orthogonal to the remaining residual, its
    squared norm is exactly the explained energy. No division is required. -/
theorem residual_orthogonal_gain (rows : ResidualRows)
    (orthogonal : residualCross (rows.map (fun row => (row.1 - row.2, row.2))) = 0) :
    residualEnergy Prod.fst rows =
      residualEnergy (fun row => row.1 - row.2) rows + residualEnergy Prod.snd rows := by
  have h : residualCross (rows.map (fun row => (row.1 - row.2, row.2))) =
      residualCross rows - residualEnergy Prod.snd rows := by
    clear orthogonal
    induction rows with
    | nil => simp [residualCross, residualEnergy]
    | cons row rest ih =>
      simp only [List.map_cons, residualCross, residualEnergy, Int.sub_mul] at *
      omega
  have identity := residual_energy_difference rows
  omega

end VisuaML
