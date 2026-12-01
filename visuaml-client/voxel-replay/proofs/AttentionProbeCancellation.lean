import Lean

namespace VisuaML

/-- At an observer whose own state is held fixed, the residual coefficient
    disappears from the response. The remaining terms share a scalar factor. -/
theorem fixed_observer_response
    (x before after localWeight valueWeight productWeight : Int) :
    (localWeight*x + valueWeight*after + productWeight*(x*after)) -
      (localWeight*x + valueWeight*before + productWeight*(x*before)) =
    (valueWeight + productWeight*x)*(after-before) := by
  simp only [Int.add_mul, Int.mul_sub, ← Int.mul_assoc]
  omega

/-- Two remote interventions at the same observer obey a relation independent
    of all readout weights. Cross-multiplication also covers zero responses. -/
theorem fixed_observer_cross_relation
    (x base first second localWeight valueWeight productWeight : Int) :
    let output := fun message =>
      localWeight*x + valueWeight*message + productWeight*(x*message)
    (output first - output base)*(second-base) =
      (output second - output base)*(first-base) := by
  dsimp only
  rw [fixed_observer_response, fixed_observer_response]
  ac_rfl

end VisuaML
