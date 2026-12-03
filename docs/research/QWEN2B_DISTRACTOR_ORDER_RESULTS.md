# Distractor order changes recall at fixed token count

The [frozen runner](../../visuaml-client/voxel-replay/tools/bench_qwen2b_distractor_order.py)
at `353e4e5` follows the [distractor factorial](QWEN2B_SELECTIVE_WRITE_FACTORIAL_RESULTS.md).
It reuses the eight holdout facts and shifted template. Every memory
write occurs at the original code boundary. The resulting cache is
continued through the common text up to the country declaration, then
branched to controlled token sequences. A is “The lantern went out.”
and B is “The baker swept floors.” Each block includes its leading
newline and has six tokens. AB and BA have identical token counts and
multisets, and end in the same period token.

| Appended blocks | Attention-only direct exact | 12-layer direct exact | 18-layer direct exact | 12-layer joint with retention | 18-layer joint with retention |
| --- | ---: | ---: | ---: | ---: | ---: |
| None | 0/8 | 0/8 | 5/8 | 0/8 | 4/8 |
| A | 1/8 | 2/8 | 5/8 | 2/8 | 4/8 |
| B | 4/8 | 8/8 | 8/8 | 7/8 | 7/8 |
| AA | 1/8 | 3/8 | 4/8 | 3/8 | 4/8 |
| AB | 1/8 | 5/8 | 8/8 | 4/8 | 7/8 |
| BA | 4/8 | 8/8 | 8/8 | 7/8 | 7/8 |
| BB | 3/8 | 7/8 | 8/8 | 7/8 | 7/8 |

The joint endpoint requires exact completion and direct answers without
losing an individually correct old answer. Both matrix-write policies
retained exact completion on all eight facts in every condition. The
unedited model produced no exact new-code answers. In the order
comparison, BA raised the direct-question margin over AB in seven of
eight cases for each matrix policy, with one tie. The median within-case
gain was 0.219 logits for both policies. The 12-layer policy flipped
three answers across the exact boundary, whereas the full policy stayed
exact on both orders. The attention-only direct-question margin rose
in all eight cases, and its exact count changed from 1/8 to 4/8.

Comparing AA and BA holds the final block and total token count fixed.
The large change under the smaller write therefore cannot be explained
by the final block alone. The added text can also help rather than
degrade recall, as shown by the no-block and B results. This establishes
dependence on sequence content and order for this controlled pair.
It does not distinguish attention rerouting from changes in recurrent
state or attribute the result to any particular word.

The blocks and questions are appended as explicit token sequences for
control of the comparison. Their concatenation need not reproduce the
tokenization of a single joined string. The facts are reused in one
checkpoint and the edits use answer-bearing donors. The seven contexts
are repeated probe conditions, not independent facts.

The [CUDA receipt](../../visuaml-client/voxel-replay/evidence/local-qwen2b-distractor-order-cuda.json)
records the exact block tokens, probe margins, and generated token
sequences. The empty context key denotes no appended blocks. In the
same local CUDA Torch and locked Transformers environment run
`tools/bench_qwen2b_distractor_order.py <2B checkpoint> evidence/local-qwen2b-selective-write-factorial-cuda.json <output> --device cuda`
from the replay directory.
