import Lean

namespace VisuaML

inductive RuleExpr where
  | notebook | archive | dispatch
  | neg (p : RuleExpr)
  | meet (p q : RuleExpr)
  | join (p q : RuleExpr)
  | exclusive (p q : RuleExpr)
  | one (p q r : RuleExpr)

def exactlyOne (p q r : Bool) : Bool :=
  (p && !q && !r) || (!p && q && !r) || (!p && !q && r)

theorem exactlyOne_bits (p q r : Bool) :
    ((p ^^ q ^^ r) && !(p && q && r)) = exactlyOne p q r := by
  cases p <;> cases q <;> cases r <;> decide

def RuleExpr.evaluate (row : Nat) : RuleExpr → Bool
  | .notebook => row.testBit 0
  | .archive => row.testBit 1
  | .dispatch => row.testBit 2
  | .neg p => !(p.evaluate row)
  | .meet p q => p.evaluate row && q.evaluate row
  | .join p q => p.evaluate row || q.evaluate row
  | .exclusive p q => p.evaluate row ^^ q.evaluate row
  | .one p q r => exactlyOne (p.evaluate row) (q.evaluate row) (r.evaluate row)

def RuleExpr.compile : RuleExpr → BitVec 8
  | .notebook => 0xAA
  | .archive => 0xCC
  | .dispatch => 0xF0
  | .neg p => ~~~p.compile
  | .meet p q => p.compile &&& q.compile
  | .join p q => p.compile ||| q.compile
  | .exclusive p q => p.compile ^^^ q.compile
  | .one p q r => (p.compile ^^^ q.compile ^^^ r.compile) &&& ~~~(p.compile &&& q.compile &&& r.compile)

private theorem first_mask (row : Fin 8) : (0xAA : BitVec 8).getLsbD row = row.val.testBit 0 := by
  exact (by decide : ∀ r : Fin 8, (0xAA : BitVec 8).getLsbD r = r.val.testBit 0) row

private theorem second_mask (row : Fin 8) : (0xCC : BitVec 8).getLsbD row = row.val.testBit 1 := by
  exact (by decide : ∀ r : Fin 8, (0xCC : BitVec 8).getLsbD r = r.val.testBit 1) row

private theorem third_mask (row : Fin 8) : (0xF0 : BitVec 8).getLsbD row = row.val.testBit 2 := by
  exact (by decide : ∀ r : Fin 8, (0xF0 : BitVec 8).getLsbD r = r.val.testBit 2) row

/-- The compiled eight-bit policy agrees with the expression at every valuation. -/
theorem rule_mask_eval (expression : RuleExpr) (row : Fin 8) :
    expression.compile.getLsbD row = expression.evaluate row := by
  have h := row.isLt
  induction expression <;>
    simp only [RuleExpr.compile, RuleExpr.evaluate, first_mask, second_mask, third_mask,
      BitVec.getLsbD_not, BitVec.getLsbD_and, BitVec.getLsbD_or, BitVec.getLsbD_xor,
      decide_true, Bool.true_and, *, exactlyOne_bits]

/-- Matching all eight expression results fixes the execution result on every
    later read with the same literal comparisons. This is conditional on how
    the record values and literals are bound to the three input bits. -/
theorem audited_rule_agrees
    (published expected : RuleExpr) (audit : ∀ row : Fin 8, published.evaluate row = expected.evaluate row)
    (current : Fin 8) : published.compile.getLsbD current = expected.evaluate current := by
  rw [rule_mask_eval, audit current]

end VisuaML
