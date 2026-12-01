import Lean

namespace VisuaML

/-- A readout depends only on inputs related to its output index. -/
def LocalOn {Index : Type} {Input Output : Type}
    (visible : Index → Index → Prop) (f : (Index → Input) → Index → Output) : Prop :=
  ∀ i x y, (∀ j, visible i j → x j = y j) → f x i = f y i

/-- Changing an input outside the readout's declared support cannot move it. -/
theorem local_readout_unchanged {Index Input Output : Type}
    {visible : Index → Index → Prop} {f : (Index → Input) → Index → Output}
    (locality : LocalOn visible f) {i : Index} {x y : Index → Input}
    (agrees : ∀ j, visible i j → x j = y j) :
    f x i = f y i :=
  locality i x y agrees

/-- An intervention contrast excludes the declared locality for that readout. -/
theorem contrast_refutes_locality {Index Input Output : Type}
    {visible : Index → Index → Prop} {f : (Index → Input) → Index → Output}
    {i : Index} {x y : Index → Input}
    (agrees : ∀ j, visible i j → x j = y j) (contrast : f x i ≠ f y i) :
    ¬ LocalOn visible f :=
  fun locality => contrast (local_readout_unchanged locality agrees)

/-- Receptive fields compose by relation composition. This applies regardless
    of whether a stage is linear, trained, or handwritten. -/
theorem compose_local_readouts {Index Input Hidden Output : Type}
    {first second : Index → Index → Prop}
    {f : (Index → Input) → Index → Hidden} {g : (Index → Hidden) → Index → Output}
    (localF : LocalOn first f) (localG : LocalOn second g) :
    LocalOn (fun i k => ∃ j, second i j ∧ first j k) (fun x => g (f x)) := by
  intro i x y agrees
  apply localG i
  intro j next
  apply localF j
  intro k prior
  exact agrees k ⟨j, next, prior⟩

end VisuaML
