import Lean

namespace VisuaML

/-- A packed read contributes zero adjoint to a different parameter branch. -/
theorem branch_adjoint_zero_off_slice {Branch : Type}
    (active : List Branch) (adjoint : Branch → Branch → Int) (wanted : Branch)
    (offDiagonal : ∀ i j, i ≠ j → adjoint i j = 0)
    (absent : wanted ∉ active) :
    (active.map (fun i => adjoint i wanted)).sum = 0 := by
  induction active with
  | nil => simp
  | cons head tail ih =>
    have different : head ≠ wanted := by
      intro equality
      apply absent
      simp [equality]
    have absentTail : wanted ∉ tail := by
      intro mem
      exact absent (List.mem_cons_of_mem head mem)
    simp [offDiagonal head wanted different, ih absentTail]

/-- If each active score sees only its own parameter slice, the cotangent
    of their sum recovers the intended branch coordinate exactly. -/
theorem branch_adjoint_packed_exact {Branch : Type}
    (active : List Branch) (adjoint : Branch → Branch → Int) (wanted : Branch)
    (offDiagonal : ∀ i j, i ≠ j → adjoint i j = 0)
    (unique : active.Nodup) (present : wanted ∈ active) :
    (active.map (fun i => adjoint i wanted)).sum = adjoint wanted wanted := by
  induction active with
  | nil => simp at present
  | cons head tail ih =>
    have parts := List.nodup_cons.mp unique
    by_cases same : head = wanted
    · subst head
      simp [branch_adjoint_zero_off_slice tail adjoint wanted offDiagonal parts.1]
    · have tailMem : wanted ∈ tail := by
        simpa [Ne.symm same] using present
      simp [offDiagonal head wanted same, ih parts.2 tailMem]

end VisuaML
