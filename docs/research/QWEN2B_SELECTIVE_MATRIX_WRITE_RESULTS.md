# A recurrent subset selected for retention fails to improve held-out behavior

The [frozen runner](../../visuaml-client/voxel-replay/tools/bench_qwen2b_selective_matrix_write.py)
at `01004af` follows the
[buffer-localization experiment](QWEN2B_RECURRENT_TRACE_LOCALIZATION_RESULTS.md).
At the end of the two code tokens it copies donor attention history,
optionally copies donor matrices in selected recurrent layers, and
continues through the same remaining tokens. Convolution buffers remain
from the old cache. The discovery grid compares three six-layer bands,
their pairwise combinations, a half-strength all-layer interpolation,
and attention-only and all-matrix controls.

The selector first maximizes cases where both new-code queries are exact
and no initially exact guard is lost. It then prefers more correct new
answers on cases without guard loss, fewer lost guard answers, fewer
matrix layers, and lower matrix dose, in that order. The selected policy
is fixed before holdout inference. Evaluation uses different facts, a
different distractor, and the inserted-sentence template. The facts
were used in earlier experiments, but never to choose this policy.
All eight cases in each split passed alignment.

The early-plus-late bands won on discovery. They write twelve matrix
layers at full strength and leave the middle six unchanged. The selected
arm passed the primary criterion on 4/8 discovery cases versus 2/8 with
all eighteen matrix layers. It lost four initially exact individual
guard answers versus six under the all-matrix control.

| Held-out write | Exact completion | Exact direct question | Both guards exact | Both new exact with no guard loss | Initially exact guards lost |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unedited | 0/8 | 0/8 | 8/8 | 0/8 | 0/16 |
| Attention only | 5/8 | 0/8 | 8/8 | 0/8 | 0/16 |
| Attention and all eighteen matrix layers | 8/8 | 2/8 | 7/8 | 1/8 | 1/16 |
| Attention and selected twelve matrix layers | 8/8 | 1/8 | 7/8 | 0/8 | 1/16 |

The discovery improvement did not transfer. Both matrix writes recovered
all eight completions and lost Morocco's archive answer. The full matrix
write also answered Nepal's direct question while preserving both guards.
The selected subset missed that question. In Morocco, attention-only left
the archive margin at +0.4375. All matrices moved it to −0.1875, and the
subset moved it to a tie that the greedy continuation resolved
incorrectly. Both writes made the direct question exact for that case.

Changing the facts, distractor and template together leaves the cause of
transfer failure unresolved. The selection tests coarse layer bands and
two doses. It cannot show that more selective directions or different
doses would fail. The benchmark uses answer-bearing donors and two
retention probes, and the result does not support general continual
learning or production speed claims.

The [CUDA receipt](../../visuaml-client/voxel-replay/evidence/local-qwen2b-selective-matrix-write-cuda.json)
records the frozen policy, discovery ranking, and held-out tokens and
margins. Use the previous local CUDA Torch and locked Transformers
environment. Run
`tools/bench_qwen2b_selective_matrix_write.py <2B checkpoint> evidence/local-qwen2b-recurrent-trace-localization-cuda.json <output> --device cuda`
from the replay directory.
