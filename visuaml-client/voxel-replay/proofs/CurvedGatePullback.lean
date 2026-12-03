import Lean

namespace VisuaML

def mixedGateScore (a b interaction offset x y : Int) : Int :=
  offset + a*x + b*y + interaction*x*y

/-- A curved score has an exact affine tangent and a mixed remainder. -/
theorem mixed_gate_local_expansion (a b c offset x y dx dy : Int) :
    mixedGateScore a b c offset (x+dx) (y+dy) =
      mixedGateScore a b c offset x y + (a+c*y)*dx + (b+c*x)*dy + c*dx*dy := by
  unfold mixedGateScore
  grind

/-- Axis-only probes cannot distinguish rules that differ only in a
    mixed term, even when both original coordinates are sampled. -/
theorem axis_probes_hide_mixed_term (probes : List (Int × Int))
    (axes : ∀ p ∈ probes, p.1*p.2 = 0) (a b offset c d : Int) (distinct : c ≠ d) :
    (∀ p ∈ probes, mixedGateScore a b c offset p.1 p.2 = mixedGateScore a b d offset p.1 p.2) ∧
      mixedGateScore a b c offset 1 1 ≠ mixedGateScore a b d offset 1 1 := by
  constructor
  · intro p member
    simp only [mixedGateScore, Int.mul_assoc, axes p member, Int.mul_zero, Int.add_zero]
  · simp only [mixedGateScore, Int.mul_one]
    omega

/-- If the affine tangent exceeds the absolute mixed remainder, it
    certifies the true side of the curved gate for that perturbation. -/
theorem tangent_certifies_positive_side (a b c offset x y dx dy bound : Int)
    (remainder : -bound ≤ c*dx*dy)
    (margin : bound < mixedGateScore a b c offset x y + (a+c*y)*dx + (b+c*x)*dy) :
    0 < mixedGateScore a b c offset (x+dx) (y+dy) := by
  rw [mixed_gate_local_expansion]
  omega

end VisuaML
