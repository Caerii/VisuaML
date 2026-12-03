import Std

namespace VisuaML.LayerCacheRepair

-- Each layer consumes a hidden state and produces the next hidden state and
-- its own cache entry. All inputs needed by the layer must be in State or
-- captured by the layer function.
def run {State Cache : Type} : List (State → State × Cache) → State → State × List Cache
  | [], state => (state, [])
  | layer :: layers, state =>
      let (next, entry) := layer state
      let (final, entries) := run layers next
      (final, entry :: entries)

theorem run_append {State Cache : Type} (pre suffix : List (State → State × Cache))
    (state : State) :
    run (pre ++ suffix) state =
      let (middle, entries) := run pre state
      let (final, later) := run suffix middle
      (final, entries ++ later) := by
  induction pre generalizing state with
  | nil => simp [run]
  | cons layer pre ih =>
      simp only [List.cons_append, run]
      cases layer state with
      | mk next entry =>
        rw [ih]

-- Reusing the old prefix cache is sound when the new execution gives exactly
-- the same boundary state AND exactly the same prefix cache entries.
theorem repair_from_boundary {State Cache : Type}
    (oldPrefix newPrefix suffix : List (State → State × Cache))
    (state : State) (samePrefix : run oldPrefix state = run newPrefix state) :
    run (newPrefix ++ suffix) state =
      let (middle, entries) := run oldPrefix state
      let (final, later) := run suffix middle
      (final, entries ++ later) := by
  rw [run_append, ← samePrefix]

-- Equal boundary activations do not imply equal prefix cache entries.
def oldLayer (n : Nat) : Nat × Nat := (n, 0)
def newLayer (n : Nat) : Nat × Nat := (n, 1)

theorem boundary_equal_but_cache_stale :
    (run [oldLayer] 0).1 = (run [newLayer] 0).1 ∧
    (run [oldLayer] 0).2 ≠ (run [newLayer] 0).2 := by
  decide

end VisuaML.LayerCacheRepair

