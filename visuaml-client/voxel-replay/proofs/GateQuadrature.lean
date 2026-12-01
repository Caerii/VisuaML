import Lean

namespace VisuaML

/-- The midpoint derivative recovers a quadratic's exact finite increment. -/
theorem quadratic_midpoint_increment (x displacement : Int) :
    (x + displacement)^2 - x^2 =
      (2*x + displacement)*displacement := by
  grind

/-- Clearing denominators in the cubic midpoint rule exposes a cubic
    residual in the length of the corner displacement. -/
theorem cubic_corner_midpoint_error (x displacement : Int) :
    4*((x + displacement)^3 - x^3) -
      3*(2*x + displacement)^2*displacement = displacement^3 := by
  grind

end VisuaML
