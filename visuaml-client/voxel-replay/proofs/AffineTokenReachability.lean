import Lean

namespace VisuaML

/-- A target wins a pair at an affine port exactly when the gain clears its gap. -/
theorem affine_pair_weak (a zt zj vt vj : Int) :
    zt + a * vt ≥ zj + a * vj ↔ a * (vt - vj) ≥ zj - zt := by
  rw [Int.mul_sub]
  omega

/-- A lower-index competitor requires a strict inequality under first-index tie-breaking. -/
theorem affine_pair_strict (a zt zj vt vj : Int) :
    zt + a * vt > zj + a * vj ↔ a * (vt - vj) > zj - zt := by
  rw [Int.mul_sub]
  omega

end VisuaML
