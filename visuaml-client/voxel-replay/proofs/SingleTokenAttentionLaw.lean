import Lean

namespace VisuaML

/-- Each coordinate's squared norm follows a quadratic under an affine edit. -/
theorem squared_affine_edit (x d strength : Int) :
    (x - strength * d)^2 = x^2 - 2 * strength * (x * d) + strength^2 * d^2 := by
  grind

/-- A softmax head mixes the source value with the mean of the other values.
    Here the equation is cleared of its denominator, `rest + source`. -/
theorem single_source_attention_mixture (rest source mean value : Int) :
    (rest + source) * mean + source * (value - mean) = rest * mean + source * value := by
  grind

end VisuaML
