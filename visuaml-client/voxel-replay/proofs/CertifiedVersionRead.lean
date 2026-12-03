import Lean

namespace VisuaML

/-- A certified read can be served only under the witness version.
    A mismatched version or an unavailable certificate uses exact lookup. -/
def serveCertifiedVersion {Version Value : Type} [DecidableEq Version]
    (lookup : Version → Value) (current witness : Version) (inferred : Value)
    (certified : Bool) : Value :=
  if current = witness ∧ certified = true then inferred else lookup current

/-- The neural branch still requires a witness bound to the requested version.
    Soundness is conditional on the read certificate at that witness. -/
theorem certified_version_matches_lookup {Version Value : Type} [DecidableEq Version]
    (lookup : Version → Value) (current witness : Version) (inferred : Value)
    (certified : Bool) (sound : certified = true → inferred = lookup witness) :
    serveCertifiedVersion lookup current witness inferred certified = lookup current := by
  unfold serveCertifiedVersion
  split
  · next premises =>
    rw [sound premises.2, premises.1]
  · rfl

end VisuaML
