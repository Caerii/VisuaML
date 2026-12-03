# Attention and recurrent buffers carry different parts of the order effect

The [frozen runner](../../visuaml-client/voxel-replay/tools/bench_qwen2b_distractor_mediation.py)
at `6904cc0` replays the [token-matched AB and BA distractors](QWEN2B_DISTRACTOR_ORDER_RESULTS.md)
on the same eight Qwen 2B records. Directly before the question, it grafts
the opposite order's full attention history, all recurrent buffers,
recurrent matrices alone, or convolution buffers alone. Both orders have
identical token counts. Each read starts from an isolated copy. This
intervenes on the state at recall time. It does not identify where the
two continuations first diverged inside the model.

All 256 native probe readouts matched the prior run exactly, including
generated tokens and first-token margins. Recombining BA attention with
AB recurrence gave identical readouts whether assembled from the AB or
BA recipient, as did the reciprocal pairing.

| 12-layer write before the distractor | A–B recipient, exact direct answer | B–A recipient, exact direct answer | A–B median paired margin change |
| --- | ---: | ---: | ---: |
| Native order state | 5/8 | 8/8 | 0 |
| Swap attention only | 7/8 | 7/8 | +0.094 |
| Swap all recurrent buffers | 7/8 | 7/8 | +0.094 |
| Swap recurrent matrices only | 8/8 | 4/8 | +0.219 |
| Swap convolution buffers only | 4/8 | 8/8 | −0.063 |

Margin changes compare the expected first token with its strongest
alternative relative to the native recipient. The same median changes
held for the fixed new-versus-old first-token contrast. BA matrices
improved the AB margin in all eight cases, while BA convolution
buffers lowered it in seven and tied in one. In the reverse direction,
AB matrices lowered the BA margin in seven cases and tied in one.
AB convolution buffers improved the margin in all eight. Swapping
the matrices and convolution buffers together had a smaller median
effect than swapping only the matrices. The two components can
therefore act in opposing directions in this intervention.

The attention-only writing policy showed the same direction of
median effects on AB recipients. BA matrices improved its margin by
0.219 logits and BA convolution reduced it by 0.063. Under the
all-matrix writing policy, AB and BA already recalled all eight
direct answers, yet the corresponding swaps changed their margins by
+0.219 and −0.125. These are distinct comparisons between what was
written before the distractor and what was grafted after it.

In the 12-layer policy, replacing all attention or all recurrence
in AB raised the number of cases with both new answers and both
guards exact from four to six. The isolated matrix and convolution
swaps measured only the direct question, so their improved direct
recall cannot establish retention. The swaps use memories from the
alternate order, which contains the donor fact. The dataset reuses
eight facts, one distractor pair, one checkpoint, and one prompt family.
Grafted caches can mix states that an ordinary continuation would
never produce. The result supports a causal contribution at the
read boundary in this setting.

The [CUDA receipt](../../visuaml-client/voxel-replay/evidence/local-qwen2b-distractor-mediation-cuda.json)
records the native replay check, fixed contrasts, margins, and tokens.
Use the local 2B checkpoint with the previous CUDA Torch and locked
Transformers setup. Run
`tools/bench_qwen2b_distractor_mediation.py <2B checkpoint> evidence/local-qwen2b-distractor-order-cuda.json <output> --device cuda`
from the replay directory.
