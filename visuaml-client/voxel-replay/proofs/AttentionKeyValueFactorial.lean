import Lean

namespace VisuaML

/-- Integer coordinate identity for a key/value factorial at a fixed query.
    Probabilities and values below are exact scalar quantities. -/
theorem key_value_factorial (clean moved value delta : Int) :
    moved * (value + delta) - moved * value - clean * (value + delta) + clean * value =
      (moved - clean) * delta := by
  grind

/-- Multi-slot factorial: sum the signed interaction in each slot. -/
theorem key_value_factorial_sum (slots : List (Int × Int × Int × Int)) :
    (slots.map (fun (clean, moved, value, delta) =>
      moved * (value + delta) - moved * value - clean * (value + delta) + clean * value)).sum =
    (slots.map (fun (clean, moved, _, delta) => (moved - clean) * delta)).sum := by
  induction slots with
  | nil => simp
  | cons item tail ih =>
    rcases item with ⟨clean, moved, value, delta⟩
    simp only [List.map_cons, List.sum_cons, key_value_factorial]

end VisuaML
