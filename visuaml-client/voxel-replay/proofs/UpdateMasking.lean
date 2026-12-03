import Lean

namespace VisuaML

/-- When the unchanged component is false, an AND masks any update to the
    other component. All values refer to the same input and version context. -/
theorem and_update_masked (stable before after : Bool) (h : stable = false) :
    (stable && before) = (stable && after) := by
  simp [h]

/-- When the unchanged component is true, OR masks the other component. -/
theorem or_update_masked (stable before after : Bool) (h : stable = true) :
    (stable || before) = (stable || after) := by
  simp [h]

end VisuaML
