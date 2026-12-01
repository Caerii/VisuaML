import Lean

namespace VisuaML

/-- Accumulate successive signed contributions along a sequence of scores. -/
def sumScoreInnovations : Int → List Int → Int
  | _, [] => 0
  | first, next :: rest => (next - first) + sumScoreInnovations next rest

/-- A suffix may transport each intermediate quantity differently.
    Once the transported quantities use a common scalar readout, successive
    differences sum to the final score change. -/
theorem score_innovations_telescope (first : Int) (later : List Int) :
    first + sumScoreInnovations first later =
      later.foldl (fun _ next => next) first := by
  induction later generalizing first with
  | nil => simp [sumScoreInnovations]
  | cons next rest ih =>
    simp only [sumScoreInnovations, List.foldl_cons]
    have h := ih next
    omega

end VisuaML
