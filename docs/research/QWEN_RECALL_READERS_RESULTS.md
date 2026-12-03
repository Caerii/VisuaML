# Two Qwen attention heads contribute to wording-sensitive recall

The [wording study](QWEN_RECALL_WORDING_RESULTS.md) found a cache that returned
the new code under field completion and the old code under a direct question.
The [frozen intervention runner](../../visuaml-client/voxel-replay/tools/bench_qwen_recall_readers.py)
at `edd8e7f` tested all eight records. It reused the same donor-transplanted
cache and moved post-gating attention-head outputs at the final query token,
immediately before the output projection. Layers and query heads are zero-based.
The tested heads, layer 15 head 7 and layer 19 head 1, came from the earlier
[attention-code study](S_ATTENTION_CODE_EDIT.md). Adjacent heads in their
respective shared key/value groups supplied a control. Each model run then
generated the expected number of code tokens with the hooks removed after the
first prediction.

| Head output substituted | Direct question, median change in new vs. old logit | Exact new code | Field completion, median change | Exact new code |
| --- | ---: | ---: | ---: | ---: |
| Unmodified or self-swap | 0 | 5/8 | 0 | 7/8 |
| Both selected heads, from other wording | +1.000 | 6/8 | −0.719 | 4/8 |
| Layer 15 head 7 | +0.781 | 6/8 | −0.688 | 4/8 |
| Layer 19 head 1 | +0.250 | 5/8 | −0.063 | 6/8 |
| Both adjacent heads | −0.094 | 3/8 | +0.094 | 7/8 |

The contrast is the first new-code token logit minus the first old-code token
logit. Moving both selected outputs increased that contrast in eight of eight
direct questions and reduced it in eight of eight field completions. Layer 15
head 7 alone showed the same sign pattern. In Germany, that head's field
completion output changed the direct answer from `silver bell` to
`white cloud`. In the reverse direction its substitution lost exact recall
for Greece, Ireland, and Canada. All sixteen self-swaps matched their native
scores and tokens exactly. All sixteen unmodified outputs matched the prior
wording receipt token for token.

This localizes a contribution to the final query read. It leaves open which
upstream computations changed the head output. The substitution transfers the
whole post-gating head output across prompts of different lengths, so it can
transfer value content as well as the result of attention routing. It does not
isolate query, key, value or gating effects, and it can create activations the
model would not ordinarily produce in the recipient prompt. The adjacent
control shares the key/value group, but is not matched for activation change
norm. The original cache was built using the desired donor fact. This study
reuses one checkpoint and eight previously studied records, and does not
establish general recall repair or retention for patched queries.

The [CUDA receipt](../../visuaml-client/voxel-replay/evidence/local-qwen-recall-readers-cuda.json)
records exact generated tokens and contrasts. The run used the same local
CUDA Torch and locked Transformers setup as the wording study. Pass the local
checkpoint, `evidence/local-s-attention-code-edit.json`, and an output path to
`tools/bench_qwen_recall_readers.py` from `visuaml-client/voxel-replay`. Set
`--device cuda` when using the CUDA research environment.
