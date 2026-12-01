import Lean

namespace VisuaML

/-- A separable readout has vanishing two-by-two minors, so a nonzero
    minor excludes a one-factor representation. -/
theorem rank_one_cross {X Y : Type} (left : X → Int) (right : Y → Int)
    (x x₀ : X) (y y₀ : Y) :
    (left x * right y) * (left x₀ * right y₀) =
      (left x * right y₀) * (left x₀ * right y) := by
  ac_rfl

theorem nonzero_minor_refutes_one_factor {X Y : Type} (f : X → Y → Int)
    (x x₀ : X) (y y₀ : Y)
    (witness : f x y * f x₀ y₀ ≠ f x y₀ * f x₀ y) :
    ¬ ∃ (left : X → Int) (right : Y → Int), ∀ a b, f a b = left a * right b := by
  intro ⟨left, right, productEq⟩
  apply witness
  simpa only [productEq] using rank_one_cross left right x x₀ y y₀

/-- Anchoring a single product shifts each factor independently. -/
theorem anchored_product (a a₀ b b₀ : Int) :
    a*b - a*b₀ - a₀*b + a₀*b₀ = (a-a₀)*(b-b₀) := by
  simp only [Int.sub_mul, Int.mul_sub]
  omega

def rotatedMonomial (u v : Int) : Int :=
  (u+v)^3 * (u-v)

def anchoredRotatedMonomial (u v : Int) : Int :=
  rotatedMonomial u v - rotatedMonomial u 0 - rotatedMonomial 0 v + rotatedMonomial 0 0

/-- The product x³y is rank one in x,y. Rotate the coordinates and its
    anchored readout has a nonzero minor. Multiplying by the normalization
    constant of the orthogonal rotation has no effect on the obstruction. -/
theorem rotating_ports_can_raise_rank :
    ¬ ∃ (left right : Int → Int), ∀ u v, anchoredRotatedMonomial u v = left u * right v := by
  apply nonzero_minor_refutes_one_factor anchoredRotatedMonomial 1 2 1 2
  decide

end VisuaML
