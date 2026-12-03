import Lean

namespace VisuaML

def majority3 (a b c : Bool) : Bool := (a && b) || (a && c) || (b && c)

/-- Two observations matching the target force the majority to match it. -/
theorem majority_correct_of_two (a b c target : Bool)
    (two : (a = target ∧ b = target) ∨ (a = target ∧ c = target) ∨
      (b = target ∧ c = target)) : majority3 a b c = target := by
  cases a <;> cases b <;> cases c <;> cases target <;> simp_all [majority3]

/-- Three identical observations convey no additional information by voting. -/
theorem majority_identical (a : Bool) : majority3 a a a = a := by
  cases a <;> decide

end VisuaML
