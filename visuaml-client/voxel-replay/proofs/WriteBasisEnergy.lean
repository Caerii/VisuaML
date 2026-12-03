import Lean

namespace VisuaML

structure WriteAxis where
  position : Nat
  feature : Nat
  magnitude : Nat

def writeEnergy : List WriteAxis → Nat
  | [] => 0
  | axis :: rest => axis.magnitude * axis.magnitude + writeEnergy rest

def projectedWriteEnergy : List WriteAxis → Nat
  | [] => 0
  | axis :: rest =>
    (axis.position * axis.feature) * (axis.position * axis.feature) *
      (axis.magnitude * axis.magnitude) + projectedWriteEnergy rest

/-- Once the two factors are diagonalized, uniform factor bounds give
    product bounds on the squared norm of every coefficient direction.
    Natural coordinates can encode magnitudes in fixed-point units. -/
theorem projected_write_energy_bounds (axes : List WriteAxis)
    (positionMin positionMax featureMin featureMax : Nat)
    (bounded : ∀ axis ∈ axes,
      (positionMin ≤ axis.position ∧ axis.position ≤ positionMax) ∧
      (featureMin ≤ axis.feature ∧ axis.feature ≤ featureMax)) :
    (positionMin * featureMin) * (positionMin * featureMin) * writeEnergy axes ≤
      projectedWriteEnergy axes ∧
    projectedWriteEnergy axes ≤
      (positionMax * featureMax) * (positionMax * featureMax) * writeEnergy axes := by
  induction axes with
  | nil => simp [writeEnergy, projectedWriteEnergy]
  | cons axis rest ih =>
    obtain ⟨⟨pmin, pmax⟩, ⟨fmin, fmax⟩⟩ := bounded axis (by simp)
    obtain ⟨restLow, restHigh⟩ := ih (fun a mem => bounded a (by simp [mem]))
    have low : positionMin * featureMin ≤ axis.position * axis.feature :=
      Nat.mul_le_mul pmin fmin
    have high : axis.position * axis.feature ≤ positionMax * featureMax :=
      Nat.mul_le_mul pmax fmax
    have firstLow := Nat.mul_le_mul_right (axis.magnitude * axis.magnitude) (Nat.mul_le_mul low low)
    have firstHigh := Nat.mul_le_mul_right (axis.magnitude * axis.magnitude) (Nat.mul_le_mul high high)
    constructor
    · simpa only [projectedWriteEnergy, writeEnergy, Nat.mul_add] using Nat.add_le_add firstLow restLow
    · simpa only [projectedWriteEnergy, writeEnergy, Nat.mul_add] using Nat.add_le_add firstHigh restHigh

end VisuaML
