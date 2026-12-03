# Can a brief response probe pay for itself?

The [write-space experiment](QWEN_CROSSED_ANSWER.md) measured higher
overlap and lower direct transfer on the full-attention checkpoint.
Here a selector decides which of two writes to verify first. A failed
first candidate falls back to the other candidate and still requires
exact notebook and archive recall on two wordings.

## The prospective comparison

The cohort contains twelve new fact combinations. Both archive
contexts must align and pass all original and corrected readbacks.
The recipient has the distinct archive code. Its own top-two donor
directions set the norm cap for both candidates. Direct transfer uses
the shared-code context's donor direction, rescaled to this cap.
Even the direct route therefore pays for the recipient's original
and corrected caches and recipient basis in this prototype.

The fixed policies start with the recipient's own reconstruction or the
transferred direction. A fifth reference attempts only the recipient
reconstruction. Geometry-first attempts transfer when the source
direction's projected norm fraction is at least 0.80. Response-first
reads the two target and two archive margins at zero and half dose in
one two-row batch per cue. It attempts transfer when all four linear
extrapolations reach a 0.125-logit reserve at full dose. These rules
were frozen before inspecting the full-dose results. The half-dose
calibration uses canonical cues. Native verification stops after the
canonical pair fails, and separately checks the alternate wording on
success.

The stage ledger pays for recipient setup, source setup when needed,
the selected diagnostic and the attempted native verifications. It
also gives a warm-source calculation with the source setup already
available. Qualification reads are reported separately. The ledger
replays timed stages from the audit with counterfactual ordering. It
does not measure a live serving policy. The stage sum excludes model
start, loop overhead, and materializing the two small-factor full
write matrices, while native patch construction is charged.

## How much can a selector save?

The perfect-order reference picks the lower observed cost of the two
fallback orders independently for every case. Both orders reach the
same maximum verified coverage. Relative to the better fixed order,
the difference is headroom for any selector using these same routes.
Even perfect predictions cannot recover a probe whose cost exceeds
that headroom. The lower bound applies to fixed-point measured
costs and the two-order decision problem.
[Lean cost proof](../../visuaml-client/voxel-replay/proofs/TransferOrderCost.lean)

The curvature audit replays zero and half margins, checks their
identity with the original receipt, and observes the finite-edit
error at full dose in the same two-row numerical shape. For a smooth
fixed-rival margin $m$, the secant error
$m(1)-2m(1/2)+m(0)$ is the integral of $m''(u+v)$ over the
half-unit square. A uniform curvature bound $M$ would put an
$M/4$ bound on that error. The measured margins use the strongest
rival at each dose, which can switch. Pointwise audit errors do not
give a uniform certificate for new inputs.

A paired verification check also feeds the complete recall cue in
one forward call against the candidate cache. It uses the same
greedy continuations and early exit as token-at-a-time replay.
The audit times both paths in alternating order, reproduces the
frozen serial readbacks, and checks emitted tokens and acceptance.

[Frozen selector runner](../../visuaml-client/voxel-replay/tools/bench_qwen_transfer_gate.py) ·
[Curvature audit](../../visuaml-client/voxel-replay/tools/audit_qwen_gate_curvature.py) ·
[Stage ledger](../../visuaml-client/voxel-replay/tools/summarize_qwen_transfer_gate.py)
