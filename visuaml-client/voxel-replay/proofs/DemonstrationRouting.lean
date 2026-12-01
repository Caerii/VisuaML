import Lean

namespace VisuaML

/-- One scalar response under bounded additive measurement error. -/
def admitsResponse (prediction observed radius : Int) : Prop :=
  prediction - radius ≤ observed ∧ observed ≤ prediction + radius

theorem directional_witness_excludes_zero (observed radius : Int)
    (outside : observed < -radius ∨ radius < observed) :
    ¬ admitsResponse 0 observed radius := by
  unfold admitsResponse
  omega

theorem separated_response_intervals (left right observed leftRadius rightRadius : Int)
    (separated : left + leftRadius < right - rightRadius) :
    ¬ (admitsResponse left observed leftRadius ∧ admitsResponse right observed rightRadius) := by
  unfold admitsResponse
  omega

theorem reflected_difference_noise_bound (error reflectedError radius : Int)
    (first : admitsResponse 0 error radius)
    (second : admitsResponse 0 reflectedError radius) :
    admitsResponse 0 (error - reflectedError) (2 * radius) := by
  unfold admitsResponse at *
  omega

end VisuaML
