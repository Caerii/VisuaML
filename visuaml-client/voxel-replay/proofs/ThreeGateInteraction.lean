import Lean

namespace VisuaML

/-- The third finite difference of a score on a three-edit cube. -/
def threeEditInteraction (f : Bool → Bool → Bool → Int) : Int :=
  f true true true - f true true false - f true false true - f false true true +
    f true false false + f false true false + f false false true - f false false false

/-- Pairwise functions can be arbitrary. Their sum has zero third interaction. -/
theorem pairwise_score_has_no_third_interaction
    (ab ac bc : Bool → Bool → Int) :
    threeEditInteraction (fun a b c => ab a b + ac a c + bc b c) = 0 := by
  dsimp only [threeEditInteraction]
  omega

/-- Taking the third edit first expresses the cube as a conditional pair contrast. -/
theorem conditional_third_edit (f : Bool → Bool → Bool → Int) :
    threeEditInteraction f =
      (f true true true - f true true false) -
      (f true false true - f true false false) -
      (f false true true - f false true false) +
      (f false false true - f false false false) := by
  dsimp only [threeEditInteraction]
  omega

/-- The square law at each of three gated products gives sixth-order scaling. -/
theorem triple_product_offset_scaling (a b c influence : Int) :
    ((2*a)^2)*((2*b)^2)*((2*c)^2)*influence =
      64*(a^2*b^2*c^2*influence) := by
  grind

end VisuaML
