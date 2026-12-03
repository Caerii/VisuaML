# Carrying both Qwen3.5 memory states across a recall cue

The [transfer-optimization audit](QWEN_TRANSFER_SELECTION.md) found
that a single cached forward over the cue changed all nine previously
passing direct transfers on Qwen3.5-0.8B. The pinned hybrid layer used
its saved convolution and recurrent states for one-token decoding.
Its multi-token branch started the delta recurrence from an empty
matrix and convolved the cue without the saved tail.

## Repair and ablations

The warm adapter keeps the stock model forward and replaces the two
linear-attention kernels for the duration of a cached, unmasked cue.
It explicitly restores the saved projected convolution tail and
carries the resulting tail forward. It supplies the initialized
recurrent matrix to either the PyTorch recurrent scan or the block
kernel. Both choices keep the same attention cache, rotary positions,
projection weights, and output heads. This is a version-scoped
experiment with exclusive model access during the override.

The recall audit compares cold replay, convolution-only restoration,
recurrent-only restoration, and both warm kernels on the frozen
direct writes. It compares the two complete warm paths with serial
decoding on recipient reconstruction. Timing covers patch construction
and verification with the same canonical early exit; the basis and
model are prepared outside the timed stage. The original serial
readbacks must match the earlier receipt. Two inputs also compare
the states immediately after the cue, before any emitted token
can change the trajectory.

On separate text histories, the partition test checks two-token cues,
two different histories in a batch, and a 65-token cue crossing the
block boundary. It compares a single warm scan, a single warm block,
and two warm blocks with the actual serial state and next four greedy
tokens. That comparison tests sustained replay separately from
success of the notebook edit.

The partition study also executes a guarded route. It tries one warm
block and keeps its four-token continuation when every chosen token
leads its runner-up by more than 0.50 logits. Otherwise it restarts
from the original cache and reads the cue serially. The fixed
margin is an experimental heuristic. A verified uniform bound on
logit error would be needed to turn it into a certificate.

## What the initial matrix carries

For fixed projections, a gated delta update has the form

$$
S_t = e^{g_t}(I-\beta_t k_t k_t^\mathsf{T}) S_{t-1}
       + \beta_t k_t v_t^\mathsf{T}.
$$

The second term writes the cue's own information. Comparing two
initial states with identical projections cancels that term. The
boundary-state difference is transported by the product of the
first factors, and each query can read the surviving difference.
Forgetting the matrix therefore removes the transported contribution
of the earlier text. Forgetting the convolution tail can also change
the projections for early cue tokens. Those changes can propagate
through later recurrent updates even after the original tail has
left the convolution window.

The Lean result checks composition of the fixed-suffix difference law
given its per-step hypothesis. The empirical ablations are needed
because changing a state in an earlier layer can change the projections
used by later layers. The Lean result does not certify equality of
floating-point kernels or identify a model's circuit.
[Boundary transport proof](../../visuaml-client/voxel-replay/proofs/WarmStateTransport.lean)

## Frozen recall cohort on Qwen3.5-0.8B

| Cue path | Direct verified | Direct token-readback differences | Own verified | Own verification |
| --- | ---: | ---: | ---: | ---: |
| Serial | 9/11 | 0 | 11/11 | 45.12 s |
| Cold chunk | 0/11 | 36 | — | — |
| Convolution only | 0/11 | 29 | — | — |
| Recurrent matrix only | 8/11 | 3 | — | — |
| Both states, scan | 8/11 | 3 | 11/11 | 13.72 s |
| Both states, block | 8/11 | 3 | 11/11 | 12.88 s |

The full warm paths retained every emitted answer on the own route.
Warm block made this verified stage **3.50×** faster. Both complete
warm paths lost the same direct case, Cyprus. The intended first
notebook token led by **0.0625** logits in serial and tied in both
warm paths. The tie selected the archive token, causing the canonical
check to fail before alternate wording was evaluated. The token
difference count includes alternate wording readbacks omitted by that
early exit.

Recurrent restoration recovered the eight direct passes that both
complete warm paths recovered. Convolution restoration alone recovered
none. Both states still mattered to numerical fidelity. On the two
sampled cases, the median relative recurrent-cache error was about
**0.666** for cold replay, **0.203** for recurrent-only replay,
and **0.0055** for both states with the block kernel. The largest
comparable first-margin change on the direct route fell from
**2.0** logits with recurrent-only restoration to **0.125** with both.
The recurrent matrix therefore supports the recall response to these
edited attention caches. The intervention did not isolate where the
new code itself is stored.
[Recall and state ablation receipt](../../visuaml-client/voxel-replay/evidence/local-qwen3.5-0.8b-base-warm-chunk-cuda.json)

## Fresh histories across two checkpoints

Warm scan, warm block, and two warm blocks each matched all four
serial greedy tokens in every test on both 0.8B and 2B. The
tests include two distinct histories in a batch and a 65-token
cue. For that longest cue, warm block took **0.48 s vs 7.58 s**
on 0.8B and **0.47 s vs 8.15 s** on 2B, timing the cue stage.
The largest observed post-cue cache error across the fresh tests
and warm variants was about **1.29%** in relative L2 norm. The
largest measured logit difference was **0.25**. Matching the short
greedy continuations leaves room for this numerical state drift.

With the 0.50-logit guard, five of the six fresh tests restarted,
even though the unguarded continuations matched. In these fresh
histories the guard didn't earn back its overhead. The 65-token
results describe unguarded cue replay, not guarded generation.
[0.8B partition receipt](../../visuaml-client/voxel-replay/evidence/local-qwen3.5-0.8b-base-warm-partitions-cuda.json) ·
[2B partition receipt](../../visuaml-client/voxel-replay/evidence/local-qwen3.5-2b-base-warm-partitions-cuda.json)

## Guarded recall on the frozen cohort

The same 0.50-logit rule restarts the full verification from its
original edited cache when any warm greedy answer token has a small
lead. The separate timed comparison checked the serial reference
again in alternating order with the guarded path.

| Route | Serial and guarded verified | Restarts | Serial | Guarded |
| --- | ---: | ---: | ---: | ---: |
| Own reconstruction | 11/11 | 5 | 55.11 s | 39.59 s |
| Direct transfer | 9/11 | 4 | 49.25 s | 25.95 s |

The guarded path reproduced all serial readback tokens across both
routes, including Cyprus. It was **1.39×** as fast on own verification
and **1.90×** as fast on direct verification in this paired run. Restarts include
cases that the unguarded warm paths had decoded correctly. This is a
measured tradeoff on the same recall cohort, with the fresh partition
study providing a separate check on other text histories.
[Guarded recall receipt](../../visuaml-client/voxel-replay/evidence/local-qwen3.5-0.8b-base-guarded-recall-cuda.json)

## Reproduction

Use the CUDA Torch and locked research dependencies from the
[rank-two study](QWEN_CROSSED_ANSWER.md). The recall and guarded
benchmarks take a local checkpoint, its hybrid prospective transfer
receipt, and an output path. The fresh partition benchmark takes a
checkpoint and an output path. The adapter and recall audit were
frozen at `c0c887a`, the partition benchmark at `a902121`, and
the guarded recall test at `885071d`.

[Warm adapter](../../visuaml-client/voxel-replay/tools/qwen35_warm_chunk.py) ·
[Recall audit](../../visuaml-client/voxel-replay/tools/bench_qwen35_warm_chunk.py) ·
[Partition audit](../../visuaml-client/voxel-replay/tools/bench_qwen35_warm_partitions.py) ·
[Guarded recall audit](../../visuaml-client/voxel-replay/tools/bench_qwen35_guarded_recall.py) ·
[Receipt summary](../../visuaml-client/voxel-replay/tools/summarize_qwen35_warm_chunk.py)
