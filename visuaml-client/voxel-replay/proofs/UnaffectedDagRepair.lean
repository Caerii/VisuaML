import Std

namespace VisuaML

-- Edges point from a dependent node to a strictly earlier input.
-- The step premise is the deterministic evaluator contract: whenever
-- a node's own input and dependencies agree, its output agrees.
theorem untouched_nodes_agree {Value : Type} (old new : Nat → Value)
    (depends : Nat → Nat → Prop) (affected : Nat → Prop)
    (ordered : ∀ i j, depends i j → j < i)
    (closed : ∀ i j, depends i j → affected j → affected i)
    (step : ∀ i, ¬ affected i →
      (∀ j, depends i j → old j = new j) → old i = new i) :
    ∀ i, ¬ affected i → old i = new i := by
  intro i
  induction i using Nat.strongRecOn with
  | ind i previous =>
    intro clean
    apply step i clean
    intro j dependency
    exact previous j (ordered i j dependency) (fun changed => clean (closed i j dependency changed))

end VisuaML
