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

[Warm adapter](../../visuaml-client/voxel-replay/tools/qwen35_warm_chunk.py) ·
[Recall audit](../../visuaml-client/voxel-replay/tools/bench_qwen35_warm_chunk.py) ·
[Partition audit](../../visuaml-client/voxel-replay/tools/bench_qwen35_warm_partitions.py)
