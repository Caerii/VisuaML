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
namespace VisuaML

/-- A separating observable rules out every edit in the allowed target set. -/
theorem separating_observable_prevents_transfer
    {Edit : Type u} {Trace : Type v} {Score : Type w}
    (allowed : Edit → Prop) (targetTrace : Edit → Trace)
    (desired : Trace) (score : Trace → Score) (zero : Score)
    (targetZero : ∀ edit, allowed edit → score (targetTrace edit) = zero)
    (sourceNonzero : score desired ≠ zero) :
    ¬ ∃ edit, allowed edit ∧ targetTrace edit = desired := by
  rintro ⟨edit, permitted, equality⟩
  exact sourceNonzero (equality ▸ targetZero edit permitted)

/-- A conservative lower bound can allow some leakage in a witness. -/
theorem observable_error_lower_bound
    (desiredScore targetScore leakage : Int) (targetBound : targetScore ≤ leakage) :
    desiredScore - leakage ≤ desiredScore - targetScore := by
  omega

/-- A finite zero prefix certifies every later output when an exact recurrence
    of the stated order is already known and zero is a fixed point. -/
theorem recurrence_zero_prefix
    {Output : Type u} (trace : Nat → Output) (zero : Output)
    (order : Nat) (combine : (Fin order → Output) → Output)
    (atZero : combine (fun _ => zero) = zero)
    (law : ∀ step, order ≤ step →
      trace step = combine (fun i => trace (step-order+i.val)))
    (initial : ∀ step, step < order → trace step = zero) :
    ∀ step, trace step = zero := by
  intro step
  induction step using Nat.strongRecOn with
  | ind step earlier =>
    by_cases before : step < order
    · exact initial step before
    · have after : order ≤ step := by omega
      rw [law step after]
      have allZero : (fun i : Fin order => trace (step-order+i.val)) = (fun _ => zero) := by
        funext i
        apply earlier
        have within := i.isLt
        omega
      rw [allZero, atZero]

end VisuaML
