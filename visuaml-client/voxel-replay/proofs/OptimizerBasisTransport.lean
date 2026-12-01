import Lean

namespace VisuaML

/-- A row combining two nonzero coordinates distinguishes equal diagonal data
    with opposite cross terms. The identity applies over any commutative ring,
    with the nonzero conclusion here checked over the integers. -/
theorem mixed_square_gap (a b : Int) :
    (a+b)*(a+b) - (a-b)*(a-b) = 4*(a*b) := by
  simp only [Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
  rw [Int.mul_comm b a]
  omega

theorem mixed_square_distinguishes (a b : Int) (ha : a ≠ 0) (hb : b ≠ 0) :
    (a+b)*(a+b) ≠ (a-b)*(a-b) := by
  intro equal
  have gap := mixed_square_gap a b
  have nonzero : a*b ≠ 0 := Int.mul_ne_zero ha hb
  omega

end VisuaML
