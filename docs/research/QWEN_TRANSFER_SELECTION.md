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

## Qwen3.5-0.8B Base

Eleven of twelve pairs qualified. Own reconstruction passed **11/11**
and direct transfer passed **9/11**. The geometry rule would have tried
transfer in six cases, five of which passed. The response rule would
also have tried transfer in six cases, four of which passed. Its two
false passes already failed canonical recall. All nine direct passes
on the canonical cues also passed the alternate wording.

| First choice | Exact after fallback | Source cold | Source warm |
| --- | ---: | ---: | ---: |
| Own reconstruction | 11/11 | 76.22 s | 76.22 s |
| Direct transfer | 11/11 | 92.57 s | 78.93 s |
| Geometry gate | 11/11 | 91.44 s | 77.80 s |
| Half-dose response gate | 11/11 | 111.97 s | 98.33 s |
| Perfect ordering | 11/11 | 76.22 s | 74.21 s |

The half-dose probes took **17.70 s**. Even a perfect ordering could
save only **2.02 s** with the source warm. The score ranking agreed with
38.9% of positive-negative direct-transfer pairs, counting ties as
half. Geometry reached 50.0%. This cohort has two direct failures, so
these ranking figures are descriptive.
[0.8B prospective CUDA receipt](../../visuaml-client/voxel-replay/evidence/local-qwen3.5-0.8b-base-transfer-gate-cuda.json)

## Qwen2.5-0.5B

Seven of twelve pairs qualified. Own reconstruction passed **6/7**.
Direct transfer passed **1/7**, a case also solved by reconstruction.
Geometry sent all seven cases to direct verification. The response
gate sent five, including the one success. The sole direct success
had the highest retention of the seven, yielding perfect rank
agreement from just one positive case. The frozen retention threshold
still selected every failure.

| First choice | Exact after fallback | Source cold | Source warm |
| --- | ---: | ---: | ---: |
| Own only | 6/7 | 21.98 s | 21.98 s |
| Own then fallback | 6/7 | 22.99 s | 22.81 s |
| Direct then fallback | 6/7 | 30.03 s | 27.58 s |
| Geometry gate | 6/7 | 30.03 s | 27.58 s |
| Half-dose response gate | 6/7 | 35.55 s | 33.10 s |
| Perfect ordering with fallback | 6/7 | 22.99 s | 22.65 s |

The half-dose probes took **6.50 s**. The best fixed fallback order
had only **0.16 s** of headroom with a warm source. Across both
checkpoints, the source had no cold-start headroom and no direct-only
success. This bounds what selecting an order can buy on the measured
routes and cohort.
[0.5B prospective CUDA receipt](../../visuaml-client/voxel-replay/evidence/local-qwen2.5-0.5b-transfer-gate-cuda.json)

## Extrapolation and cache replay

At full dose, strict signs on the four teacher-forced margins agreed
with canonical greedy success in all 18 audited cases. The median
absolute half-dose extrapolation error for the second notebook
token was **2.75 logits** on 0.8B and **2.54 logits** on 0.5B.
The overall maximum errors were **4.06** and **4.95** logits.
Every direct candidate that passed both canonical cues passed the
alternate wording as well. The response gate's false passes came
from predicting the canonical margins poorly before the full edit.

Feeding the full cue in one call dropped the nine 0.8B direct passes
and changed 36 emitted cue answers or whether they were reached.
The pinned Transformers 5.5.4 hybrid implementation selects its
cached convolution and recurrent state only for a one-token call.
Its multi-token branch passes an empty initial recurrent state into
the chunk rule. Thus this optimization changes the hybrid cache
semantics under that runtime.

The full-attention 0.5B run reproduced every direct-route token and
acceptance result with chunked cues. Its timed direct verification
stage fell from **9.69 s** to **2.56 s** on the seven qualified cases.
The largest comparable first-margin difference was about
**0.000015 logits**. These totals include candidate patch
construction and native verification.
[0.8B curvature and chunk audit](../../visuaml-client/voxel-replay/evidence/local-qwen3.5-0.8b-base-transfer-curvature-cuda.json) ·
[0.5B curvature and chunk audit](../../visuaml-client/voxel-replay/evidence/local-qwen2.5-0.5b-transfer-curvature-cuda.json)

On the fixed own-reconstruction route for 0.5B, chunked replay
matched every emitted token and all **6/7** acceptances. Timed
verification fell from **17.66 s to 4.36 s**, a **4.05×** speedup
for patching and native verification on these same cases. This
retains the measured coverage of the fastest order while reducing
the cost of its required work.
[Fixed recipient-route CUDA receipt](../../visuaml-client/voxel-replay/evidence/local-qwen2.5-0.5b-recipient-chunk-cuda.json)

## Reproduction

Run the stage benchmark with the CUDA Torch and locked research
dependencies from the [rank-two study](QWEN_CROSSED_ANSWER.md).
It takes a local checkpoint and an output path. Select
`--full-attention` for Qwen2.5-0.5B. The two replays take the
checkpoint, its prospective receipt, and a separate output path.
The study used the selector from commit `72e8f42`, the audit from
`5cfd47a`, and the fixed-route comparison from `feb9ac1`.

[Frozen selector runner](../../visuaml-client/voxel-replay/tools/bench_qwen_transfer_gate.py) ·
[Curvature audit](../../visuaml-client/voxel-replay/tools/audit_qwen_gate_curvature.py) ·
[Fixed-route comparator](../../visuaml-client/voxel-replay/tools/bench_qwen_recipient_chunk.py) ·
[Stage ledger](../../visuaml-client/voxel-replay/tools/summarize_qwen_transfer_gate.py)
