# Contextual code edits with earlier-answer guards

The [protocol](QWEN2_CONTEXT_GUARDED_EDITS_PROTOCOL.md) and runner were committed as `f2e2415` before the CPU run. All eight authored registry-code prompts were eligible: the clean Qwen2.5-0.5B model missed the specified current code's first token while predicting both earlier factual guard answers correctly. With two layers and two heads per prompt, there were 32 correlated intervention sites. Token boundaries were validated, and gradient-forward and no-op checks matched exactly at recorded precision.

| Policy | Accepted sites | Selected target token correct | Selected target and both guards correct | Charged candidate evaluations |
| --- | ---: | ---: | ---: | ---: |
| Target-only backtracking | 11/32 | 1/32 | 1/32 | 156 |
| Guard-aware backtracking | 11/32 | 1/32 | 1/32 | 156 |

The policies selected exactly the same candidates: none of those 11 broke an earlier guard's greedy answer. The guard-aware check therefore did not improve measured retention in this test. The minimum-eligibility rule for the comparison was met, but the target behavior was poor: most sites abstained, and a positive margin change generally did not make the correct code the top token. The median selected margin gain was 0.293 logit.

Across all 160 audited candidate evaluations, 37 generated the specified target token as the next greedy token, at 14 distinct sites. **36 of those 37 exceeded the preset 0.05 target-distribution TV limit**; one met it. None changed either guard's greedy answer, but guard distributions could still move: the maximum guard TV across all candidates was 0.322. Thus retaining two top tokens is a weak protection measure, while the target-TV cap can reject otherwise target-correct candidates. Neither observation identifies a generally appropriate threshold.

The guards are earlier teacher-forced positions within the same prompt, not independently generated old-task answers or fresh conversations. The target is one token in a synthetic current-versus-old code task; the model was not asked to produce a complete explanation. The temporary query/key interventions were not persisted, and all policies used target-local gradients. This negative result does not establish general continual-learning performance or the usefulness of the guard-aware policy on workloads where it actually rejects an edit.

Reproduce from `visuaml-client/voxel-replay`, with the compatible isolated Transformers environment and local backend on `PYTHONPATH`, using `python -m unittest discover -s tools -p test_qwen2_context_guarded_edits.py` and `python tools/bench_qwen2_context_guarded_edits.py <checkpoint> <output>`. The [receipt](../../visuaml-client/voxel-replay/evidence/local-qwen2-context-guarded-edits.json) records all prompt screens, candidates and guard distributions.
