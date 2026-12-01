import Lean

namespace VisuaML

/-- Clear factors of two in the two-trajectory product decomposition.
    The product of the mean activations and the product of their signed
    half-differences add up to the mean of the observed products. -/
theorem midpoint_product_split (a b c d : Int) :
    2 * (a*c + b*d) = (a+b)*(c+d) + (a-b)*(c-d) := by
  grind

/-- A linear map of the up path leaves its midpoint unchanged. This scalar
    identity is the contribution of one weight to that property. -/
theorem linear_path_midpoint (weight a b : Int) :
    weight*(a+b) = weight*a + weight*b := by
  grind

end VisuaML
