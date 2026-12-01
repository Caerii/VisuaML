import Lean

namespace VisuaML

/-- Each edit's isolated response is multiplied by its own normalization.
    The sum of these terms can be written using a single shared normalization
    and a correction for the competing mass changes at the other positions. -/
theorem attention_edit_competition (edits : List (Int × Int)) (total : Int) :
    (edits.map (fun (change, response) => (1 + change) * response)).sum =
      (1 + total) * (edits.map Prod.snd).sum -
        (edits.map (fun (change, response) => (total - change) * response)).sum := by
  induction edits with
  | nil => simp
  | cons edit tail ih =>
    obtain ⟨change, response⟩ := edit
    simp only [List.map_cons, List.sum_cons]
    rw [ih]
    grind

end VisuaML
