import Lean

namespace VisuaML

-- One state coordinate: ua and ub are the initial state's read at the
-- two addresses; overlap is their dot product. The second write reads the
-- state produced by the first, and each write first decays that state.
theorem decayed_delta_order_coordinate
    (s a b ua ub overlap x y alpha beta da db : Int) :
    (db * (da*s + alpha*a*(x-da*ua)) +
      beta*b*(y-db*(da*ub + alpha*overlap*(x-da*ua)))) -
    (da * (db*s + beta*b*(y-db*ub)) +
      alpha*a*(x-da*(db*ua + beta*overlap*(y-db*ub)))) =
    alpha*a*(db-1)*x + beta*b*(1-da)*y +
      alpha*beta*overlap*(da*a*(y-db*ub) - db*b*(x-da*ua)) := by
  grind

-- Even disjoint addresses need not commute when later writes decay memory.
theorem orthogonal_decay_witness :
    ((0 : Int) * (1 * 0 + 1 * 1 * (1 - 1 * 0)) +
      1 * 0 * (0 - 0 * (1 * 0 + 1 * 0 * (1 - 1 * 0)))) -
    (1 * (0 * 0 + 1 * 0 * (0 - 0 * 0)) +
      1 * 1 * (1 - 1 * (0 * 0 + 1 * 0 * (0 - 0 * 0)))) = -1 := by
  decide

end VisuaML
