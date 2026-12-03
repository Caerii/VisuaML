# Convolution buffers dominate the visible trace while matrices help recall

The [frozen runner](../../visuaml-client/voxel-replay/tools/bench_qwen2b_recurrent_trace_localization.py)
at `8dc3cef` separates the recurrent intervention from the
[post-code propagation experiment](QWEN2B_TRACE_PROPAGATION_RESULTS.md).
It reuses eight facts in both templates and intervenes just after reading
the code. The arms copy full convolution buffers, full recurrent matrices,
or both buffers in one of three six-layer recurrent bands. They also test
attention with matrices. All subsequent tokens are identical across
conditions. The combined intervention reconstructs every donor cache tensor
before continuation. All sixteen case and template pairs completed.

A trace projection here is the signed component along the fully
transplanted donor change, divided by the full change's squared norm.
Relative error compares the complete vectors, including directions
orthogonal to the donor change. Both metrics concatenate the measured
tokens in the relevant segment. Scores in the table are medians across
the eight records.

| Donor state copied | Original pre-distractor projection / error | Inserted pre-distractor projection / error | Original distractor projection | Inserted distractor projection |
| --- | ---: | ---: | ---: | ---: |
| Both recurrent buffers | 1.00 / 0.08 | 0.99 / 0.10 | 0.92 | 0.93 |
| Convolution buffers | 0.85 / 0.36 | 0.84 / 0.37 | 0.61 | 0.64 |
| Recurrent matrices | 0.28 / 0.82 | 0.28 / 0.82 | 0.28 | 0.27 |
| Early recurrent band | 0.60 / 0.62 | 0.61 / 0.60 | 0.75 | 0.71 |
| Middle recurrent band | 0.41 / 0.73 | 0.40 / 0.74 | 0.19 | 0.23 |
| Late recurrent band | 0.01 / 0.99 | 0.01 / 0.99 | 0.00 | 0.01 |

The three bands were layers (0, 1, 2, 4, 5, 6), (8, 9, 10, 12, 13, 14),
and (16, 17, 18, 20, 21, 22), using zero-based indices. Before the
distractor, the early band on its own reproduced nearly the full donor
direction at full-attention layers 3 and 7. The middle band contributed
more at layers 11 and 15. The band interventions have different nonlinear
continuations. Their separate projections need not add to the full
recurrent projection.

The Qwen checkpoint config sets the short convolution kernel to four.
Its boundary buffer swap still changed attention records inside the later
distractor, after substantially more than four input tokens. That is
consistent with an early perturbation propagating into later state.
It does not show that the original buffer contents survive unchanged or
which subsequent pathway maintains the perturbation.

| Donor state copied | Original completion | Original direct question | Original both guards | Inserted completion | Inserted direct question | Inserted both guards |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unedited | 0/8 | 0/8 | 6/8 | 0/8 | 0/8 | 8/8 |
| Attention only | 1/8 | 3/8 | 5/8 | 3/8 | 3/8 | 7/8 |
| Attention and recurrent matrices | 4/8 | 7/8 | 2/8 | 6/8 | 7/8 | 7/8 |
| Attention and both recurrent buffers | 8/8 | 6/8 | 2/8 | 6/8 | 8/8 | 7/8 |

None of the recurrent-only arms returned an exact new code. Adding matrices
to attention raised the first-token margin for the direct question in every
case, with median gains of +0.500 and +0.531 logits. It lowered the archive
margin in every case, with medians −0.406 and −0.500 respectively. The
recurrent matrices therefore matter for generated recall even though they
recreate much less of the observed later trace than the convolution buffers.
The experiment does not isolate a layer needed for successful recall or
exhaustively test attention combinations with the layer bands.

The 10-row batch changed two near-tie exact labels relative to the prior
five-row replay, both in the inserted joint arm. All other exact labels for
the overlapping arms matched. These results use answer-bearing donors and
reused facts in one checkpoint. The per-layer trace data are descriptive
readouts of the specified interventions.

The [CUDA receipt](../../visuaml-client/voxel-replay/evidence/local-qwen2b-recurrent-trace-localization-cuda.json)
records per-case, per-segment and per-layer results. In the same CUDA Torch
and locked Transformers environment, run
`tools/bench_qwen2b_recurrent_trace_localization.py <2B checkpoint> evidence/local-qwen2b-trace-propagation-cuda.json <output> --device cuda`
from the replay directory.
