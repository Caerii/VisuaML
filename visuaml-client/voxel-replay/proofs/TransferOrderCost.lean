import Lean

namespace VisuaML

structure TransferOrderCost where
  ownFirst : Nat
  directFirst : Nat
  probe : Nat
  choosesOwnFirst : Bool

def idealOrderCost : List TransferOrderCost → Nat
  | [] => 0
  | item :: rest => min item.ownFirst item.directFirst + idealOrderCost rest

def diagnosticCost : List TransferOrderCost → Nat
  | [] => 0
  | item :: rest => item.probe + diagnosticCost rest

def paidOrderCost : List TransferOrderCost → Nat
  | [] => 0
  | item :: rest =>
      item.probe + (if item.choosesOwnFirst then item.ownFirst else item.directFirst) +
        paidOrderCost rest

/-- A diagnostic cannot beat the best order in each case even if its
    choices are perfect. Costs can be expressed in fixed-point units. -/
theorem paid_order_cost_floor (items : List TransferOrderCost) :
    idealOrderCost items + diagnosticCost items ≤ paidOrderCost items := by
  induction items with
  | nil => simp [idealOrderCost, diagnosticCost, paidOrderCost]
  | cons item rest ih =>
    have floor : min item.ownFirst item.directFirst ≤
        (if item.choosesOwnFirst then item.ownFirst else item.directFirst) := by
      split
      · exact Nat.min_le_left _ _
      · exact Nat.min_le_right _ _
    simp only [idealOrderCost, diagnosticCost, paidOrderCost]
    omega

/-- If the diagnostic costs at least the gap between a fixed strategy
    and the ideal case-by-case ordering, no two-order classifier pays off. -/
theorem diagnostic_cannot_improve_fixed_order
    (items : List TransferOrderCost) (fixed : Nat)
    (spent : fixed ≤ idealOrderCost items + diagnosticCost items) :
    fixed ≤ paidOrderCost items :=
  Nat.le_trans spent (paid_order_cost_floor items)

end VisuaML
