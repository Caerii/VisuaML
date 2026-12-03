# Query and gate interact during Qwen recall

The [previous head-output swap](QWEN_RECALL_READERS_RESULTS.md) showed that
layer 15 query head 7 contributes to recall across two wordings. The
[frozen runner](../../visuaml-client/voxel-replay/tools/bench_qwen_recall_query_gate.py)
at `2ed42b6` split that intervention into query-only, gate-only, and joint
swaps. It used all eight prior records with the same donor-transplanted caches
and substituted coordinates at the final query token. Qwen applies its native
query normalization and recipient-position rotary transform after the hook.
The intervention leaves that head's keys and values at their recipient values.
The gate multiplies the attention read before output projection. A query swap
in adjacent head 6 supplied a control within the same shared key/value group.

| Swap from other wording | Direct question median margin change | Exact new code | Field completion median margin change | Exact new code |
| --- | ---: | ---: | ---: | ---: |
| None or self-swap | 0 | 5/8 | 0 | 7/8 |
| Query only | +0.281 | 5/8 | −0.781 | 2/8 |
| Gate only | −0.344 | 3/8 | −0.375 | 4/8 |
| Query and gate | +0.750 | 6/8 | −0.625 | 4/8 |
| Adjacent head query only | −0.031 | 5/8 | −0.094 | 6/8 |

The margin is the first new-code token logit minus the first old-code token
logit. The selected query swap shifted the margin toward the new code for all
eight direct questions and away from it for all eight field completions.
In Germany's direct question, the baseline margin was −0.3125. The query swap
moved it to −0.125 and the gate swap to −0.5625. The joint swap moved it to
+0.1875 and produced the exact two-token target, `white cloud`. The first
prediction was intervened on and the second used the resulting native cache
with the hook removed.

For each recipient, the interaction contrast is the joint margin minus the
query-only and gate-only margins plus the native margin. It was positive in all
sixteen recipient runs, with medians +0.750 for direct questions and +0.531 for
field completion. The head already multiplies the gated and attended signals,
and downstream layers can add further nonlinear effects. This contrast
establishes non-additivity of the measured token margin in this intervention.
It does not assign the interaction to a specific downstream computation.

All sixteen baselines matched the previous reader receipt exactly, and all
sixteen self-swaps reproduced their baseline scores and output tokens. The
runner also checks that the recipient projection is unchanged before each
intervention. The two prompts differ in length and wording. The cohort reuses
eight records and one checkpoint, the old cache was edited with an
answer-bearing donor, and the control is matched by shared key/value group
rather than perturbation norm. The study measures code recall and does not test
old-fact retention under the new intervention.

The [CUDA receipt](../../visuaml-client/voxel-replay/evidence/local-qwen-recall-query-gate-cuda.json)
records the complete token readouts and margins. Use the same CUDA Torch and
locked Transformers environment as the reader study. Pass the local
checkpoint, `evidence/local-s-attention-code-edit.json`,
`evidence/local-qwen-recall-readers-cuda.json`, and an output path to
`tools/bench_qwen_recall_query_gate.py --device cuda` from the replay directory.
