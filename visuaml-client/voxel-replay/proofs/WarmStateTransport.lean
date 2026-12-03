import Lean

namespace VisuaML

/-- A fixed suffix transports a boundary-state difference by composing
    the per-step maps on differences. State and difference spaces may be
    matrix-valued; the hypothesis expresses cancellation of the shared
    innovation at each step. -/
theorem fixed_suffix_transports_boundary_difference {State Error : Type}
    (difference : State → State → Error)
    (steps : List ((State → State) × (Error → Error)))
    (transports : ∀ step ∈ steps, ∀ warm cold,
      difference (step.1 warm) (step.1 cold) = step.2 (difference warm cold))
    (warm cold : State) :
    difference
      (steps.foldl (fun state step => step.1 state) warm)
      (steps.foldl (fun state step => step.1 state) cold) =
      steps.foldl (fun error step => step.2 error) (difference warm cold) := by
  induction steps generalizing warm cold with
  | nil => rfl
  | cons step rest ih =>
    have head := transports step (by simp) warm cold
    simp only [List.foldl_cons]
    rw [ih (fun next member => transports next (by simp [member]))]
    rw [head]

/-- The scalar fixed-point case exhibits the cancellation premise used
    by the transport theorem. -/
theorem affine_innovation_cancels (scale innovation warm cold : Int) :
    (scale * warm + innovation) - (scale * cold + innovation) =
      scale * (warm - cold) := by
  rw [Int.mul_sub]
  omega

end VisuaML
