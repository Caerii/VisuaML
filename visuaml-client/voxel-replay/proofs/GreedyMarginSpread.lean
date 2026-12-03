import Lean

namespace VisuaML

-- Integer-coordinate bookkeeping for one baseline winner and competitor.
-- A global upper/lower bound on logit changes gives these premises for every
-- competitor; strict margin avoids making claims about ties.
theorem greedy_margin_spread
    (winner competitor winnerChange competitorChange lower upper : Int)
    (margin : winner - competitor > upper - lower)
    (winnerBound : lower ≤ winnerChange)
    (competitorBound : competitorChange ≤ upper) :
    winner + winnerChange > competitor + competitorChange := by
  omega

end VisuaML
