# Query and gate effects transfer to fresh facts at equal query length

The [frozen runner](../../visuaml-client/voxel-replay/tools/bench_qwen_recall_fresh.py)
at `22b87e9` reused the layer 15 head 7 intervention and the cache footprint
from the [query and gate study](QWEN_RECALL_QUERY_GATE_RESULTS.md). It specified
eight new country and code pairs, one new distractor, and a new direct question
before inference. A fixed padding ladder selected the first completion cue
that matched the direct question's token count. Both queries had 13 tokens
and ended with the same colon token. For each record, the two reads started
from the same cache and reached the same final token position. All eight
records passed the token alignment checks.

| Swap from the other wording | Direct question median margin change | Exact new code | Completion median margin change | Exact new code |
| --- | ---: | ---: | ---: | ---: |
| Unmodified edited cache | 0 | 0/8 | 0 | 6/8 |
| Query only | +0.250 | 2/8 | −0.688 | 1/8 |
| Gate only | −0.031 | 0/8 | −0.250 | 5/8 |
| Query and gate together | +0.750 | 5/8 | −0.500 | 3/8 |
| Adjacent head query and gate | +0.031 | 1/8 | +0.063 | 6/8 |
| Unmodified corrected-text cache | +0.094 | 0/8 | +0.813 | 8/8 |

Margins compare the first new-code token with the first old-code token.
Changes in the table are relative to the unmodified edited cache. The joint
swap increased the direct-question margin in all eight records and decreased
the completion margin in all eight. The query-only swap showed the same sign
pattern. The joint effect minus the two separate effects was positive in all
16 recipient runs, with medians +0.531 for the question and +0.438 for
completion. All sixteen self-swaps matched their native scores and tokens.

Matching the final position rules out a difference in token index as a
necessary explanation for this result. The padding and wording change the
preceding tokens, so the comparison leaves open which tokens or upstream
computations create the effect. The corrected-text direct question scored
zero exact answers. The scorer requires the expected two tokens immediately
and can reject a preamble. The intervention had access to another read from
the same answer-bearing donor-edited cache. The result does not demonstrate
an answer-free repair, retention after applying the intervention, or transfer
to another model. It tests fresh authored associations in the same task
family and a head selected in earlier research.

The [CUDA receipt](../../visuaml-client/voxel-replay/evidence/local-qwen-recall-fresh-cuda.json)
records the actual prompts, token IDs, decoded reads, and margins. Use the
same local CUDA Torch and locked Transformers setup as the reader study.
Pass the checkpoint, `evidence/local-s-attention-code-edit.json`, and an
output path to `tools/bench_qwen_recall_fresh.py --device cuda` from the
replay directory.
