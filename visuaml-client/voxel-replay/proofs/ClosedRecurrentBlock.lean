import Lean

namespace VisuaML

def iterateBlock (step : α → α) : Nat → α → α
  | 0, x => x
  | n+1, x => iterateBlock step n (step x)

/-- Every block may reuse the same parameter interval if one block preserves it. -/
theorem closedBlock_invariant (step : α → α) (inside : α → Prop)
    (closed : ∀ x, inside x → inside (step x)) (n : Nat) (x : α)
    (start : inside x) : inside (iterateBlock step n x) := by
  induction n generalizing x with
  | zero => exact start
  | succ n ih => exact ih (step x) (closed x start)

/-- A certified scalar block can replace each full-state block on the invariant line. -/
theorem closedBlock_lift (block : σ → σ) (scalar : α → α) (lift : α → σ)
    (inside : α → Prop) (closed : ∀ x, inside x → inside (scalar x))
    (agrees : ∀ x, inside x → block (lift x) = lift (scalar x))
    (n : Nat) (x : α) (start : inside x) :
    iterateBlock block n (lift x) = lift (iterateBlock scalar n x) := by
  induction n generalizing x with
  | zero => rfl
  | succ n ih =>
    change iterateBlock block n (block (lift x)) = lift (iterateBlock scalar n (scalar x))
    rw [agrees x start]
    exact ih (scalar x) (closed x start)

/-- Blocks may change with the control schedule when each block closes on
the same parameter set and agrees with its corresponding full-state map. -/
theorem switchedClosedBlocks_lift (blocks : List ((σ → σ) × (α → α)))
    (lift : α → σ) (inside : α → Prop)
    (valid : ∀ b ∈ blocks, ∀ x, inside x →
      inside (b.2 x) ∧ b.1 (lift x) = lift (b.2 x))
    (x : α) (start : inside x) :
    blocks.foldl (fun s b => b.1 s) (lift x) =
      lift (blocks.foldl (fun t b => b.2 t) x) := by
  induction blocks generalizing x with
  | nil => rfl
  | cons b tail ih =>
    have step := valid b (List.mem_cons_self ..) x start
    simp only [List.foldl_cons, step.2]
    exact ih (fun other member => valid other (List.mem_cons_of_mem _ member)) (b.2 x) step.1

/-- Per-block error follows the affine recurrence with additive local error
and multiplicative gain, given a bound in one common error unit. -/
theorem closedBlock_error_bound (error : Nat → Nat) (gain localError initial n : Nat)
    (start : error 0 ≤ initial)
    (step : ∀ k, error (k+1) ≤ localError + gain * error k) :
    error n ≤ iterateBlock (fun e => localError + gain * e) n initial := by
  have commute (k e : Nat) :
      iterateBlock (fun e => localError + gain * e) k (localError + gain * e) =
        localError + gain * iterateBlock (fun e => localError + gain * e) k e := by
    induction k generalizing e with
    | zero => rfl
    | succ k ih =>
      exact ih (localError + gain * e)
  induction n with
  | zero => exact start
  | succ n ih =>
    rw [iterateBlock, commute]
    exact Nat.le_trans (step n) (Nat.add_le_add_left (Nat.mul_le_mul_left gain ih) localError)

end VisuaML
