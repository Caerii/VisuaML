import Lean

namespace VisuaML

/-- One edge's score change splits into changing its weight, changing its
    value, and changing both. Summing this identity works for every head. -/
theorem attention_weight_value_split (w v dw dv : Int) :
    (w+dw)*(v+dv) - w*v = dw*v + w*dv + dw*dv := by
  grind

/-- Cross-multiplying the non-source softmax mass removes normalization.
    Both the unnormalized edge mass and the unnormalized rest mass stay
    unchanged when only the source key changes. -/
theorem unchanged_edge_rest_mass (edge rest oldSource newSource : Int) :
    edge*((rest+oldSource)-oldSource) =
      edge*((rest+newSource)-newSource) := by
  rw [Int.add_sub_cancel, Int.add_sub_cancel]

end VisuaML
