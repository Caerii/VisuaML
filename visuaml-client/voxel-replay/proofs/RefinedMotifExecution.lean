import Lean

namespace VisuaML

/-- A candidate becomes an accepted state only after the supplied check passes. -/
def checkCandidate {α β : Type} (post : α → β → Bool) (input : α) (candidate : β) :
    Option β :=
  if post input candidate then some candidate else none

/-- Repair is subject to the same check as the first candidate. -/
def verifyOrRepair {α β : Type} (post : α → β → Bool) (input : α)
    (first fallback : β) : Option β :=
  (checkCandidate post input first).orElse (fun _ => checkCandidate post input fallback)

theorem check_candidate_sound {α β : Type} (post : α → β → Bool)
    (input : α) (candidate output : β)
    (accepted : checkCandidate post input candidate = some output) :
    post input output = true := by
  cases h : post input candidate with
  | false => simp [checkCandidate, h] at accepted
  | true =>
    have equal : candidate = output := by simpa [checkCandidate, h] using accepted
    simpa [equal] using h

theorem verify_or_repair_sound {α β : Type} (post : α → β → Bool)
    (input : α) (first fallback output : β)
    (accepted : verifyOrRepair post input first fallback = some output) :
    post input output = true := by
  cases h : checkCandidate post input first with
  | none =>
    apply check_candidate_sound post input fallback output
    simpa [verifyOrRepair, h] using accepted
  | some candidate =>
    have equal : candidate = output := by simpa [verifyOrRepair, h] using accepted
    exact check_candidate_sound post input first output (by simpa [equal] using h)

end VisuaML
