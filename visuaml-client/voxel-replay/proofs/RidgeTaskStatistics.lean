import Lean

namespace VisuaML

/-- One entry of a ridge sufficient statistic after installing two tasks.
    Apply the identity to every entry of both accumulated arrays. -/
theorem ridge_task_updates_commute (existing first second : Int) :
    (existing + first) + second = (existing + second) + first := by
  grind

/-- Updating from two separate batches gives the same total contribution
    as installing their rows in one batch. -/
theorem ridge_batch_contributions (existing : Int) (first second : List Int) :
    existing + (first ++ second).sum = existing + first.sum + second.sum := by
  simp [List.sum_append, Int.add_assoc]

end VisuaML
