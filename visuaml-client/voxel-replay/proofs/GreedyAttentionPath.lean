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

end VisuaML
