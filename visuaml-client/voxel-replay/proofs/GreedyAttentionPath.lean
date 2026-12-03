import Lean

namespace VisuaML

/-- Greedy decoding retains its actual emitted tokens in the next history. -/
def greedyTokens {Token : Type} (choose : List Token → Token) (history : List Token) :
    Nat → List Token
  | 0 => []
  | n + 1 => let token := choose history
             token :: greedyTokens choose (history ++ [token]) n

/-- Strictly positive margins evaluated on an expected token path. -/
def strictTeacherPath {Token : Type} (score : List Token → Token → Int)
    (history : List Token) : List Token → Prop
  | [] => True
  | token :: rest =>
    (∀ rival, rival ≠ token → score history rival < score history token) ∧
      strictTeacherPath score (history ++ [token]) rest

/-- If every realized teacher-forced token is the unique winner, the whole
    expected sequence is the free greedy result. -/
theorem strict_teacher_path_is_greedy {Token : Type}
    (choose : List Token → Token) (score : List Token → Token → Int)
    (picksUnique : ∀ history token, (∀ rival, rival ≠ token →
      score history rival < score history token) → choose history = token)
    (answer : List Token) (history : List Token)
    (margins : strictTeacherPath score history answer) :
    greedyTokens choose history answer.length = answer := by
  induction answer generalizing history with
  | nil => rfl
  | cons token rest ih =>
    obtain ⟨head, tail⟩ := margins
    have next := picksUnique history token head
    simp only [greedyTokens, next, ih (history ++ [token]) tail]

/-- Pointwise bridge between a reference path and a perturbed token history.
    The analyst supplies independent logit-error bounds at each step. -/
def teacherScoreEnvelope {Token : Type}
    (reference actual : List Token → Token → Int) (tolerance : Nat → Int) :
    Nat → List Token → List Token → List Token → Prop
  | _, _, _, [] => True
  | step, observed, recipient, token :: rest =>
    (∀ rival, rival ≠ token →
      2 * tolerance step < reference observed token - reference observed rival ∧
      reference observed token - tolerance step ≤ actual recipient token ∧
      actual recipient rival ≤ reference observed rival + tolerance step) ∧
    teacherScoreEnvelope reference actual tolerance (step + 1)
      (observed ++ [token]) (recipient ++ [token]) rest

/-- A margin reserve bigger than twice the per-logit error preserves all
    strict teacher-forced winners on the recipient path. -/
theorem score_envelope_implies_strict_path {Token : Type}
    (reference actual : List Token → Token → Int) (tolerance : Nat → Int)
    (answer observed recipient : List Token) (step : Nat)
    (bound : teacherScoreEnvelope reference actual tolerance step observed recipient answer) :
    strictTeacherPath actual recipient answer := by
  induction answer generalizing observed recipient step with
  | nil => trivial
  | cons token rest ih =>
    obtain ⟨head, tail⟩ := bound
    constructor
    · intro rival unequal
      obtain ⟨lead, lower, upper⟩ := head rival unequal
      omega
    · exact ih (observed ++ [token]) (recipient ++ [token]) (step + 1) tail

end VisuaML
