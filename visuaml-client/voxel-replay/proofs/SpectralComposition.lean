import Lean

namespace VisuaML

universe u v w

/-- Sequential composition preserves a reducing decomposition whose inactive
    coordinates each block fixes. The coordinate map can be any decoder. -/
theorem compose_with_fixed_complement
    {State : Type u} {Active : Type v} {Inactive : Type w}
    (decode : State → Active × Inactive)
    (blocks : List ((State → State) × (Active → Active)))
    (reduces : ∀ block ∈ blocks, ∀ x,
      decode (block.1 x) = (block.2 (decode x).1, (decode x).2))
    (x : State) :
    decode (blocks.foldl (fun acc block => block.1 acc) x) =
      (blocks.foldl (fun acc block => block.2 acc) (decode x).1, (decode x).2) := by
  induction blocks generalizing x with
  | nil => simp
  | cons block rest ih =>
    have first := reduces block (by simp) x
    simp only [List.foldl_cons]
    rw [ih (fun b member => reduces b (by simp [member]))]
    rw [first]

end VisuaML
