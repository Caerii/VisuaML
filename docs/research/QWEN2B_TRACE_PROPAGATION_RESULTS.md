# Recurrent state regenerates the later attention trace

The [frozen runner](../../visuaml-client/voxel-replay/tools/bench_qwen2b_trace_propagation.py)
at `dd5aa58` tests the origin of the later attention changes found in the
[position experiment](QWEN2B_POSITION_SPECTRUM_RESULTS.md) and
[template insertion experiment](QWEN_POSITION_TEMPLATE_SHIFT_RESULTS.md).
It reuses eight facts in both templates. Old and donor prefixes first stop
at the last code token. The runner copies attention history, recurrent
matrices and convolution buffers, both pathways, or neither. It then
feeds identical subsequent tokens to all four states, one at a time in
one batch. Duplication of the both-pathways row reproduced every traced
attention tensor and all probe results exactly.

For each later token, the measurement concatenates key and value
differences in all six full-attention layers. Let the both-pathways
difference from old be $D$, the attention-only difference be $A$, and
the recurrent-only difference be $R$. The interaction is $D-A-R$.
Each projection is the inner product of a component with $D$, divided
by the squared norm of $D$. The three signed projections sum to one
per case and segment. They are alignment coefficients, not shares of
explained variance. Segment projections use concatenated token vectors
so larger donor differences receive proportionally more weight.

| Template and segment | Median attention projection | Median recurrent projection | Median interaction projection | Median recurrent-only relative error |
| --- | ---: | ---: | ---: | ---: |
| Original, after code and before distractor | 0.01 | 1.00 | −0.00 | 0.080 |
| Original, distractor | 0.07 | 0.91 | 0.02 | 0.209 |
| Inserted sentence, after code and before distractor | 0.01 | 0.99 | −0.00 | 0.096 |
| Inserted sentence, distractor | 0.06 | 0.94 | −0.01 | 0.252 |

Relative error is the norm of $R-D$ divided by the norm of $D$. Across
both templates the median norm of the combined difference falls from
43.86 at the first token after the code to 13.21 at the third. Later
tokens can increase the difference again, so the data do not establish
a monotone decay. The donor replay was segmented and batched. Its final
attention vector differed from a separately prefetched donor by a median
L2 distance of 0.91 in the original template and 0.94 after insertion.

| Intervention at the code boundary | Original completion | Original question | Original both guards | Inserted completion | Inserted question | Inserted both guards |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unedited | 0/8 | 0/8 | 6/8 | 0/8 | 0/8 | 8/8 |
| Attention only | 1/8 | 3/8 | 5/8 | 3/8 | 3/8 | 7/8 |
| Recurrent only | 0/8 | 0/8 | 2/8 | 0/8 | 0/8 | 8/8 |
| Both | 8/8 | 6/8 | 2/8 | 6/8 | 6/8 | 7/8 |

Recurrent state at the code boundary was sufficient to regenerate most
of the later attention difference, despite zero exact new-code answers.
The attention intervention copied the original code's attention records
from the donor and recovered some exact reads with much less regeneration
at later positions. This separates production of later cache changes from
the conditions needed for exact recall. The intervention does not resolve
which recurrent layers or buffers mediate propagation, which components
of the regenerated signal are useful to the reader, or whether an
independently constructed write can reproduce it. The two templates
reuse facts in one checkpoint, and all interventions use answer-bearing
donors. Guards cover the archive and country answers only.

The [CUDA receipt](../../visuaml-client/voxel-replay/evidence/local-qwen2b-trace-propagation-cuda.json)
records the position-resolved traces and exact tokens. Use the same local
CUDA Torch and locked Transformers setup. Pass the 2B checkpoint,
`evidence/local-qwen-position-template-shift-cuda.json`, and an output
path to `tools/bench_qwen2b_trace_propagation.py --device cuda` from replay.
