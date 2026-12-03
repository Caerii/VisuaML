import Lean

namespace VisuaML

/-- All untouched attention slots have the same renormalization factor.
    Their unnormalized value numerator can therefore be carried as one bucket. -/
theorem sparse_attention_rest_bucket (rest : List (Int × Int)) (scale selected : Int) :
    (rest.map (fun slot => scale * (slot.1 * slot.2))).sum + selected =
      scale * (rest.map (fun slot => slot.1 * slot.2)).sum + selected := by
  induction rest with
  | nil => simp
  | cons slot rest ih =>
    simp only [List.map_cons, List.sum_cons, Int.mul_add]
    omega

end VisuaML
