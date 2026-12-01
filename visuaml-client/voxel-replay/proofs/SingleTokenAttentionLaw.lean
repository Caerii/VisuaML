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

/-- Moving the readout's rotary map from a query to a key uses its transpose.
    This identity is per coordinate pair and needs no unit-length assumption. -/
theorem rotary_query_key_transpose (x y a b c s : Int) :
    (c*x-s*y)*a + (s*x+c*y)*b = x*(c*a+s*b) + y*(c*b-s*a) := by
  grind

/-- A common additional rotary phase scales the dot product by its squared
    length. For sine and cosine of the same phase this factor is one. -/
theorem common_rotary_phase_dot (x y a b c s : Int) :
    (c*x-s*y)*(c*a-s*b) + (s*x+c*y)*(s*a+c*b) =
      (c*c+s*s)*(x*a+y*b) := by
  grind

end VisuaML
