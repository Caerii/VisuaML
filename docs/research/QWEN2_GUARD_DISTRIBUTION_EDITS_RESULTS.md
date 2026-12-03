# Context correction with separate guard distributions

The [protocol](QWEN2_GUARD_DISTRIBUTION_EDITS_PROTOCOL.md) and runner were committed as `65f02cf` before the CPU run. Eight new synthetic code-update prompts supplied an authoritative current value. All eight were eligible: clean Qwen2.5-0.5B missed the specified target token while getting both earlier factual guard tokens right. Two layers and two heads gave 32 correlated intervention sites.

| Arm | Target-correct outcomes | Earlier guard results | Scope |
| --- | ---: | --- | --- |
| Clean model | 0/8 prompts | Both correct on 8/8 | Prompt-level |
| Reconstruction with supplied current value | 5/8 prompts | Both correct on 8/8; guard TV zero at recorded precision | Prompt-level |
| Target-only edit search | 1/32 sites | Both greedy guard tokens preserved at its one accepted site | Four sites per prompt |
| Guard-distribution edit search | 0/32 sites | Abstained at every site | Four sites per prompt |

The fixture's structured current value is exact by construction; this experiment did not implement or time extraction from the natural-language record. Reconstruction receives that same authoritative value in a fresh clean context. It is an oracle-information comparison, not a benchmark of real retrieval or version resolution.

The sole target-correct edit was the first, 10% candidate at one site. It preserved the two guard greedy tokens, but their full-distribution TV changes were 0.0846 and 0.1610, exceeding the declared 0.05 guard limit. The guard-distribution policy therefore rejected it and all other candidates. Across all 160 evaluated candidates, exactly one made the target greedy, so rejection was not merely a consequence of choosing the first passing target. The target-only policy charged 156 candidate evaluations to first success or exhaustion, and the guarded policy charged all 160. Every eligible site also required its target-local gradient and baseline checks.

Median measured reconstruction model-call time was 0.411 s, target-gradient time per intervention site 0.925 s, and candidate model-call-plus-metric time 0.470 s in this run. Prompt lengths and operations differ, measurements are local and sequential, and these numbers exclude model loading, source extraction, persistence and complete generation. They are not an end-to-end cost comparison. Gradient-forward and zero-edit checks matched exactly at recorded precision.

This is a negative result for the tested neural edit on this task: removing the impossible target-TV cap did not recover reliable corrections, while checking separate guard distributions rejected the only observed correction. The 0.05 guard threshold is an experimental choice, and the guards are teacher-forced earlier positions in the same sequence. The result does not measure independent old-task retention, fresh-conversation persistence, complete answers, real retrieval or general continual learning.

Reproduce from `visuaml-client/voxel-replay`, with the compatible isolated Transformers environment and local backend on `PYTHONPATH`, using `python -m unittest discover -s tools -p test_qwen2_guard_distribution_edits.py` and `python tools/bench_qwen2_guard_distribution_edits.py <checkpoint> <output>`. The [receipt](../../visuaml-client/voxel-replay/evidence/local-qwen2-guard-distribution-edits.json) includes every case, candidate, and reconstruction.
