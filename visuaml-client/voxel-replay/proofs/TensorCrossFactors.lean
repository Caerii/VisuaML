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

end VisuaML
