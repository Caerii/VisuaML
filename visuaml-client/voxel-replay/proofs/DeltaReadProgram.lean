import Lean

namespace VisuaML

/-- For one value coordinate, expand a read of a gated delta write into a
transported read of the old state plus the write's value offset. Here
`oldRead`, `oldKeyRead`, and `overlap` are the scalar inner products
`q·state`, `k·state`, and `q·k`. -/
theorem delta_read_pullback_coordinate
    (decay beta oldRead oldKeyRead overlap value : Int) :
    decay * oldRead + overlap * (beta * (value - decay * oldKeyRead)) =
      decay * (oldRead - (overlap * beta) * oldKeyRead) + (overlap * beta) * value := by
  grind

/-- Carrying an offset through two read-program stages preserves the
direct affine expression. -/
theorem affine_read_compose_coordinate (a b c d x : Int) :
    c * (a * x + b) + d = (c * a) * x + (c * b + d) := by
  grind

/-- A protected row with zero overlap with the transported edit direction
is unchanged for any coordinate of the rank-one value vector. -/
theorem orthogonal_read_unchanged (read overlap value : Int) (zero : overlap = 0) :
    read + overlap * value = read := by
  simp [zero]

/-- A coordinate of a factored edit can contract the downstream gradient
with the fixed value factor before transporting the key influence. -/
theorem rank_one_key_pullback_coordinate (gradient address key value : Int) :
    gradient * ((address * key) * value) = ((gradient * value) * address) * key := by
  ac_rfl

end VisuaML
