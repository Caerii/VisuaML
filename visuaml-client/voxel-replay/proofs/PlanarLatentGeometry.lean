import Lean

namespace VisuaML

/-- Adding the energy of a quarter-turn makes the resulting energy
    invariant if two quarter-turns negate a vector. -/
theorem quarter_turn_energy {Vector : Type}
    (energy : Vector → Int) (quarter opposite : Vector → Vector)
    (doubleTurn : ∀ x, quarter (quarter x) = opposite x)
    (negEven : ∀ x, energy (opposite x) = energy x)
    (x : Vector) :
    energy (quarter x) + energy (quarter (quarter x)) = energy x + energy (quarter x) := by
  rw [doubleTurn, negEven, Int.add_comm]

/-- The transverse coordinate is preserved by a shear, so the displacement
    at the inverse uses the same feature of that coordinate. -/
theorem quadratic_shear_inverse (x y shear : Int) :
    (x + shear*y*y) - shear*y*y = x := by
  omega

end VisuaML
