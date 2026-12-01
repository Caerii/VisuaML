import Lean

namespace VisuaML

def mixedContrast (base left right both : Int) : Int :=
  both - left - right + base

/-- Zero rectangles based at one origin are enough for global additive separation
    of two input blocks on their product domain. -/
theorem zero_rectangles_iff_additive {Left Right : Type}
    (readout : Left → Right → Int) (x₀ : Left) (y₀ : Right) :
    (∀ x y, mixedContrast (readout x₀ y₀) (readout x y₀) (readout x₀ y) (readout x y) = 0) ↔
      (∃ (left : Left → Int) (right : Right → Int), ∀ x y, readout x y = left x + right y) := by
  constructor
  · intro rectangles
    refine ⟨fun x => readout x y₀ - readout x₀ y₀, fun y => readout x₀ y, ?_⟩
    intro x y
    have h := rectangles x y
    unfold mixedContrast at h
    dsimp
    omega
  · intro ⟨left, right, add⟩ x y
    simp only [add, mixedContrast]
    omega

/-- Each of the four observations can have a different bounded error. -/
theorem mixed_contrast_noise (base left right both ε : Int)
    (hbase : -ε ≤ base ∧ base ≤ ε) (hleft : -ε ≤ left ∧ left ≤ ε)
    (hright : -ε ≤ right ∧ right ≤ ε) (hboth : -ε ≤ both ∧ both ≤ ε) :
    -(4*ε) ≤ mixedContrast base left right both ∧ mixedContrast base left right both ≤ 4*ε := by
  unfold mixedContrast
  omega

/-- Adding another differenced port doubles the worst-case two-sided error bound. -/
theorem difference_doubles_bound (below above bound : Int)
    (hbelow : -bound ≤ below ∧ below ≤ bound) (habove : -bound ≤ above ∧ above ≤ bound) :
    -(2*bound) ≤ above - below ∧ above - below ≤ 2*bound := by
  omega

end VisuaML
