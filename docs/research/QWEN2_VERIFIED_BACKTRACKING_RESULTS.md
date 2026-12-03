# Verified backtracking for attention edits

The [protocol](QWEN2_VERIFIED_BACKTRACKING_PROTOCOL.md) and runner were committed as `6ed968b` before the CPU run. On four fresh prompts, we used the all-position target gradient to propose independent query/shared-key edits. A candidate passed only if it reduced the original top-two margin by at least 0.01 logit while keeping the whole next-token distribution's total variation at or below 0.05.

| Policy | Passing earlier-layer sites | Candidate evaluations charged | Median candidate-evaluation time per site |
| --- | ---: | ---: | ---: |
| Fixed 10% | 7/16 | 16 | 0.298 s |
| Fixed 2.5% | 11/16 | 16 | 0.305 s |
| Descending verified backtracking | 16/16 | 38 | 0.585 s |

Backtracking checked 10%, 5%, 2.5%, 1.25% and 0.625% in order, choosing the first passing candidate. The 16 lower-layer selections were 7, 2, 2, 4 and 1 at those respective sizes. It exceeded each fixed-dose count by at least two, meeting the prespecified descriptive criterion. Its advantage over fixed 10% is partly structural: it tests that same candidate first and can only add accepted cases. The comparison to a single fixed dose does not prove optimality or cost effectiveness.

The common target-gradient calculation had a median measured time of 0.554 s per lower-layer site. Candidate timings sum recorded per-candidate observations only through the simulated policy's stopping point; every candidate was actually run for the audit. They exclude model loading, clean prefill, no-op checks, unrelated-task verification, persistence and generation. The fixed and adaptive timings are not independent end-to-end benchmarks. Gradient-forward and zero-dose checks matched ordinary inference exactly at recorded precision.

A distribution-TV threshold did not guarantee unchanged greedy output: 4/16 accepted lower-layer backtracking candidates changed the original top token, compared with 0/7 passing fixed-10% candidates and 1/11 passing fixed-2.5% candidates. At the final layer, backtracking passed 8/8, fixed 10% passed 5/8 and fixed 2.5% passed 7/8; backtracking charged 14 candidates. The procedure's objective intentionally weakens the model's own preferred token, not a verified correct answer.

This is a small, target-local controllability test using one checkpoint and four prompts. TV is measured on the same output distribution containing the target tokens, not on independent old tasks. Candidates were temporary internal interventions and were not persisted. These results do not demonstrate safe continual learning, complete-answer improvement, or a favorable total-cost tradeoff.

Reproduce from `visuaml-client/voxel-replay`, with the compatible isolated Transformers environment and local backend on `PYTHONPATH`, using `python -m unittest discover -s tools -p test_qwen2_verified_backtracking.py` and `python tools/bench_qwen2_verified_backtracking.py <checkpoint> <output>`. The [receipt](../../visuaml-client/voxel-replay/evidence/local-qwen2-verified-backtracking.json) contains every candidate and measured timing.
