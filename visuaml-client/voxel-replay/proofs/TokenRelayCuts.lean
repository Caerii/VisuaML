import Lean

namespace VisuaML

/-- Equality of the inputs a causal decoder can see up to a readout position. -/
def PrefixAgreement {State : Type} (last : Nat) (x y : Nat → State) : Prop :=
  ∀ i, i ≤ last → x i = y i

def PrefixCausal {State : Type} (block : (Nat → State) → Nat → State) : Prop :=
  ∀ last x y, PrefixAgreement last x y → PrefixAgreement last (block x) (block y)

/-- Composing causal blocks preserves the independence of a prefix from future
    edits. This allows arbitrary maps and any finite number of blocks. -/
theorem causal_stack_preserves_prefix {State : Type}
    (blocks : List ((Nat → State) → Nat → State))
    (causal : ∀ block ∈ blocks, PrefixCausal block)
    (last : Nat) (x y : Nat → State)
    (prefixSame : PrefixAgreement last x y) :
    PrefixAgreement last
      (blocks.foldl (fun state block => block state) x)
      (blocks.foldl (fun state block => block state) y) := by
  induction blocks generalizing x y with
  | nil => exact prefixSame
  | cons block rest step =>
    simp only [List.foldl_cons]
    apply step
    · intro remaining member
      exact causal remaining (by simp [member])
    · exact causal block (by simp) last x y prefixSame

/-- When the two runs start with the same local state and both attention
    contributions are fixed to the same values, the two token-local updates
    give the same readout state. The token-local maps can be nonlinear. -/
theorem clamped_two_relays {State Attention : Type}
    (first second : State → Attention → State)
    (clean edited : State) (a b : Attention)
    (sameLocalState : clean = edited) :
    second (first clean a) b = second (first edited a) b := by
  rw [sameLocalState]

end VisuaML
