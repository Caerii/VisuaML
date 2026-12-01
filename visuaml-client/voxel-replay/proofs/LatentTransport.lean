import Lean

/-!
A latent replacement can be transported through a shared state space.
The assumptions apply to actual readouts on the edited states.
Equality along ordinary trajectories alone supplies no such factorization.
-/

namespace VisuaML

universe u v w z

theorem transported_readout
    {State : Type u} {Source : Type v} {Target : Type w} {Output : Type z}
    (decodeSource : Source → State)
    (encodeTarget : State → Target) (decodeTarget : Target → State)
    (readSource : Source → Output) (readTarget : Target → Output)
    (observable : State → Output)
    (inverseTarget : ∀ x, decodeTarget (encodeTarget x) = x)
    (sourceFactors : ∀ h, readSource h = observable (decodeSource h))
    (targetFactors : ∀ h, readTarget h = observable (decodeTarget h))
    (edited : Source) :
    readTarget (encodeTarget (decodeSource edited)) = readSource edited := by
  rw [targetFactors, inverseTarget, sourceFactors]

theorem transport_composes
    {State : Type u} {Source : Type v} {Middle : Type w} {Target : Type z}
    (decodeSource : Source → State)
    (encodeMiddle : State → Middle) (decodeMiddle : Middle → State)
    (encodeTarget : State → Target)
    (inverseMiddle : ∀ x, decodeMiddle (encodeMiddle x) = x)
    (edited : Source) :
    encodeTarget (decodeMiddle (encodeMiddle (decodeSource edited))) =
      encodeTarget (decodeSource edited) := by
  rw [inverseMiddle]

theorem response_error_bound
    (sourceBefore sourceAfter targetBefore targetAfter
      canonicalBefore canonicalAfter sourceError targetError : Int)
    (s₀ : -sourceError ≤ sourceBefore - canonicalBefore)
    (s₁ : sourceBefore - canonicalBefore ≤ sourceError)
    (s₂ : -sourceError ≤ sourceAfter - canonicalAfter)
    (s₃ : sourceAfter - canonicalAfter ≤ sourceError)
    (t₀ : -targetError ≤ targetBefore - canonicalBefore)
    (t₁ : targetBefore - canonicalBefore ≤ targetError)
    (t₂ : -targetError ≤ targetAfter - canonicalAfter)
    (t₃ : targetAfter - canonicalAfter ≤ targetError) :
    -(2 * (sourceError + targetError)) ≤
        (targetAfter - targetBefore) - (sourceAfter - sourceBefore) ∧
      (targetAfter - targetBefore) - (sourceAfter - sourceBefore) ≤
        2 * (sourceError + targetError) := by
  omega

end VisuaML
