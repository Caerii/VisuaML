import Lean

namespace VisuaML

/-- One measured joint score equals its additive baseline plus two effects.
    The frozen score uses the clean downstream edit on the upstream-edited
    trajectory; the live score recomputes that edit on the new trajectory. -/
theorem gate_and_suffix_interaction
    (clean upstream downstream frozen live : Int) :
    live - upstream - downstream + clean =
      (live - frozen) + (frozen - upstream - downstream + clean) := by
  omega

/-- Replacing the recomputed downstream displacement by the original one
    exactly removes the local difference between them. -/
theorem remove_recomputed_displacement
    (hidden original recomputed : Int) :
    hidden + recomputed - (recomputed - original) = hidden + original := by
  omega

/-- Doubling both opposed gate multiplier offsets
    scales their bilinear leading term by a factor of sixteen. -/
theorem paired_quadratic_scales (a b effect : Int) :
    ((2*a)^2)*((2*b)^2)*effect = 16*(a^2*b^2*effect) := by
  grind

end VisuaML
