import Lean

namespace VisuaML

def gateWrongMargin (predicted : Int) (actual : Bool) : Nat :=
  if decide (0 < predicted) = actual then 0 else predicted.natAbs

def gateWithFallback (predicted : Int) (actual : Bool) (cut : Nat) : Bool :=
  if cut < predicted.natAbs then decide (0 < predicted) else actual

theorem gate_fallback_agrees_iff (predicted : Int) (actual : Bool) (cut : Nat) :
    gateWithFallback predicted actual cut = actual ↔ gateWrongMargin predicted actual ≤ cut := by
  by_cases correct : decide (0 < predicted) = actual
  · by_cases margin : cut < predicted.natAbs <;>
      simp [gateWithFallback, gateWrongMargin, correct, margin]
  · by_cases margin : cut < predicted.natAbs
    · simp [gateWithFallback, gateWrongMargin, correct, margin, Nat.not_le.mpr margin]
    · have small : predicted.natAbs ≤ cut := by omega
      simp [gateWithFallback, gateWrongMargin, correct, margin, small]

def gateRun {S Input : Type} (branch : S → Input → Bool)
    (step : S → Input → Bool → S) : List Input → S → List Bool × S
  | [], state => ([], state)
  | input :: rest, state =>
    let flag := branch state input
    let next := gateRun branch step rest (step state input flag)
    (flag :: next.1, next.2)

def boundedGateTrace {S Input : Type} (truth : S → Input → Bool)
    (predict : S → Input → Int) (step : S → Input → Bool → S) (cut : Nat) :
    List Input → S → Prop
  | [], _ => True
  | input :: rest, state =>
    gateWrongMargin (predict state input) (truth state input) ≤ cut ∧
      boundedGateTrace truth predict step cut rest (step state input (truth state input))

/-- Bound the wrong-branch margins along the reference path. The
    selective run then follows the same actions and reaches the same
    state, including when its state depends on previous decisions. -/
theorem bounded_reference_preserves_closed_loop {S Input : Type}
    (truth : S → Input → Bool) (predict : S → Input → Int) (step : S → Input → Bool → S)
    (cut : Nat) (controls : List Input) (state : S)
    (bounded : boundedGateTrace truth predict step cut controls state) :
    gateRun (fun s u => gateWithFallback (predict s u) (truth s u) cut) step controls state =
      gateRun truth step controls state := by
  induction controls generalizing state with
  | nil => rfl
  | cons input rest ih =>
    have band : gateWrongMargin (predict state input) (truth state input) ≤ cut := bounded.1
    have same : gateWithFallback (predict state input) (truth state input) cut = truth state input :=
      (gate_fallback_agrees_iff _ _ _).2 band
    have suffix := ih (step state input (truth state input)) bounded.2
    simp only [gateRun, same, suffix]

end VisuaML
