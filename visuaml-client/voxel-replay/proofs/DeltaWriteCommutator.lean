import Lean

namespace VisuaML

/-- A coordinate of the difference of the two delta-write orders. The
    overlap is the key pairing, and both residuals use the original state. -/
theorem delta_order_coordinate (initial ka kb ra rb alpha beta overlap : Int) :
    (initial + alpha * ka * ra + beta * kb * (rb - alpha * overlap * ra)) -
      (initial + beta * kb * rb + alpha * ka * (ra - beta * overlap * rb)) =
      alpha * beta * overlap * (ka * rb - kb * ra) := by
  grind

/-- Coordinate bookkeeping when a nonlinear rule caps or otherwise transforms
    each whole residual. Payload stability suffices for zero order difference. -/
theorem recomputed_payload_order_coordinate
    (initial ka kb first second firstAfterSecond secondAfterFirst : Int) :
    (initial + ka * first + kb * secondAfterFirst) -
      (initial + kb * second + ka * firstAfterSecond) =
      ka * (first - firstAfterSecond) + kb * (secondAfterFirst - second) := by
  grind

end VisuaML
