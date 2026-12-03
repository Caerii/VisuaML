import Lean

namespace VisuaML

def writeSlot {Key Value : Type} [DecidableEq Key]
    (key : Key) (value : Value) (state : Key → Value) : Key → Value :=
  fun slot => if slot = key then value else state slot

/-- Independently chosen values can be written to distinct slots in either order. -/
theorem disjoint_fixed_writes_commute {Key Value : Type} [DecidableEq Key]
    (a b : Key) (different : a ≠ b) (x y : Value) (state : Key → Value) :
    writeSlot b y (writeSlot a x state) = writeSlot a x (writeSlot b y state) := by
  funext slot
  by_cases ha : slot = a
  · subst slot
    simp [writeSlot, different]
  · by_cases hb : slot = b
    · subst slot
      simp [writeSlot, Ne.symm different]
    · simp [writeSlot, ha, hb]

/-- For disjoint writes whose payloads are recomputed from state, commutation
    holds exactly when each payload is stable under the other write. -/
theorem disjoint_recomputed_writes_commute_iff {Key Value : Type} [DecidableEq Key]
    (a b : Key) (different : a ≠ b)
    (first second : (Key → Value) → Value) (state : Key → Value) :
    let left := writeSlot a (first state) state
    let right := writeSlot b (second state) state
    (writeSlot b (second left) left = writeSlot a (first right) right) ↔
      (first right = first state ∧ second left = second state) := by
  dsimp only
  constructor
  · intro equal
    have atA := congrFun equal a
    have atB := congrFun equal b
    constructor
    · simpa [writeSlot, different] using atA.symm
    · simpa [writeSlot, Ne.symm different] using atB
  · rintro ⟨aStable,bStable⟩
    rw [aStable,bStable]
    exact disjoint_fixed_writes_commute a b different (first state) (second state) state

end VisuaML
