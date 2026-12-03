import Lean

namespace VisuaML

/-- Restore the writable coordinates from a reference state. -/
def resetPort {Port Rest : Type} (reference edited : Port × Rest) : Port × Rest :=
  (reference.1, edited.2)

theorem resetPort_exact_iff {Port Rest : Type} (reference edited : Port × Rest) :
    resetPort reference edited = reference ↔ edited.2 = reference.2 := by
  constructor
  · intro h
    have same := congrArg (fun state : Port × Rest => state.2) h
    exact same
  · intro h
    exact Prod.ext rfl h

/-- If a step's untouched coordinates depend only on those coordinates, then
    they propagate identically for both trajectories under the same inputs. -/
theorem resetPort_after_closed_rest {Port Rest : Type}
    (steps : List ((Port × Rest) → (Port × Rest)))
    (closed : ∀ step ∈ steps, ∀ a b, a.2 = b.2 → (step a).2 = (step b).2)
    (reference edited : Port × Rest) (sameRest : reference.2 = edited.2) :
    resetPort (steps.foldl (fun state step => step state) reference)
        (steps.foldl (fun state step => step state) edited) =
      steps.foldl (fun state step => step state) reference := by
  induction steps generalizing reference edited with
  | nil => exact (resetPort_exact_iff reference edited).2 sameRest.symm
  | cons step rest ih =>
    have sameStep := closed step (by simp) reference edited sameRest
    exact ih (fun next member => closed next (by simp [member])) _ _ sameStep

/-- If exact one-step reset holds for every replacement of the writable
    coordinates, the untouched output genuinely factors through its own input. -/
theorem resetPort_one_step_iff_factor {Port Rest : Type} (anchor : Port)
    (step : (Port × Rest) → (Port × Rest)) :
    (∀ p q r, resetPort (step (p, r)) (step (q, r)) = step (p, r)) ↔
      ∃ f : Rest → Rest, ∀ s, (step s).2 = f s.2 := by
  constructor
  · intro exactReset
    refine ⟨fun r => (step (anchor, r)).2, ?_⟩
    rintro ⟨p, r⟩
    exact (resetPort_exact_iff (step (anchor, r)) (step (p, r))).1 (exactReset anchor p r)
  · rintro ⟨f, factors⟩ p q r
    apply (resetPort_exact_iff _ _).2
    rw [factors (q, r), factors (p, r)]

end VisuaML
