# Why the original three gain matches failed

The [protocol](QWEN2_GAIN_UNMATCHED_DIAGNOSIS_PROTOCOL.md) and replay wrapper were committed as `3bf6454` before measurement. We replayed all 18 cases from the earlier [matched-gain experiment](QWEN2_ATTENTION_GAIN_MATCH_RESULTS.md), not only the three failures. The original top-two token IDs reproduced in every case; the largest difference in a recorded 10% margin change was 9.54e-6, within the predeclared 1e-5 tolerance. Gradient-forward and zero-dose checks matched exactly at recorded precision.

| Original unmatched case | Final-position gradient's own directional derivative | Omitted earlier-path contribution | True full directional derivative | Native central difference | Actual 10% change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prompt 0, layer 3, head 0 | -1.284 | +1.889 | +0.606 | +0.592 | +0.310 |
| Prompt 0, layer 3, head 7 | -3.297 | +5.680 | +2.383 | +2.408 | +0.204 |
| Prompt 2, layer 3, head 0 | -2.720 | -1.540 | -4.261 | -4.256 | +0.0363 |

For the first two cases, the direction decreases the truncated surrogate but increases the real margin even infinitesimally: the omitted earlier-position contribution outweighs the retained one. The small native finite differences agree with that diagnosis. For the third, both the true initial derivative and 2% effect were negative, but the 10% effect was positive; that is a finite-step reversal in this particular replay.

The relationship is not a simple rule that positive initial derivatives imply matching failure. Among the nine matched lower-layer cases, two final-position directions also had positive true initial derivatives, yet their 10% effects were negative. All 12 lower-layer final-position derivative signs agreed with the central finite-difference signs. The latter is an empirical check at ±0.5%, not a formal proof or a global description of the dose curve.

This is a post-hoc diagnosis of cases selected by a previous outcome, with one model and three prompts. It supports two distinct failure mechanisms for these particular interventions: missing gradient paths and finite-step nonlinearity. It does not establish their prevalence, a safe step size, improved answers, transfer, or continual learning. The [receipt](../../visuaml-client/voxel-replay/evidence/local-qwen2-gain-unmatched-diagnosis.json) includes all matched and unmatched cases and source hashes.

Reproduce from `visuaml-client/voxel-replay`, with the compatible isolated Transformers environment and local backend on `PYTHONPATH`: `python tools/bench_qwen2_gain_unmatched_diagnosis.py <checkpoint> evidence/local-qwen2-attention-gain-match.json <output>`.
