# Fresh and adversarial query-ball evaluation

The [protocol](QUERY_CERTIFICATE_ADVERSARIAL_PROTOCOL.md) and runner were committed as `49b8914` before this CPU experiment. We froze the attention-box method, generated fresh episodes under three context distortions, and compared random query perturbations with a 12-step projected margin search. All rows pool three existing synthetic checkpoints; each condition has 4,608 initially correct protected reads.

| Context distortion | Query radius | Random answer preserved | Search answer preserved | Global bound certified | Attention-box bound certified |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.65 | 0.10 | 4,602 | 4,574 | 3,918 | 4,507 |
| 0.65 | 0.25 | 4,596 | 4,306 | 5 | 3,279 |
| 0.65 | 0.50 | 4,561 | 2,127 | 0 | 12 |
| 1.25 | 0.10 | 4,588 | 4,527 | 3,736 | 4,432 |
| 1.25 | 0.25 | 4,580 | 4,166 | 12 | 3,074 |
| 1.25 | 0.50 | 4,522 | 1,937 | 0 | 10 |
| 1.75 | 0.10 | 4,583 | 4,504 | 3,605 | 4,394 |
| 1.75 | 0.25 | 4,567 | 4,103 | 13 | 2,882 |
| 1.75 | 0.50 | 4,501 | 1,878 | 0 | 8 |

The predeclared descriptive criterion passed: at radius 0.25, box coverage exceeded the prior bound at all three distortions, and no certificate falsely claimed preservation under the search. The union of the two bounds happened to equal the box count in every condition. No pairwise bound violations were recorded; maximum radius rounding excess was 1.20e-7, and every retained search margin was at least as adverse as its random starting margin.

The search highlights why random tests alone can be misleading. At distortion 1.25 and radius 0.5, 4,522 answers survived the random direction, but only 1,937 survived the particular search. The optimizer retains the worst query found per read, beginning with the random query and including the original; it is not an exact adversary and survival does not certify all possible query changes. At that radius, the box bound was nearly vacuous as well as safe against the sampled search.

Bound-only CPU timings summed across conditions were 0.950 seconds for the global bound and 1.217 seconds for the box bound, about 1.28 times as long in this run. These are sequential microbenchmarks, with the box always measured second; they exclude model loading, state construction, editing and the adversarial search, and are not an end-to-end performance comparison.

This is an independent sample of episodes and directions, not a new architecture, training run or task family. The bank, stored facts and post-edit recurrent matrix remain fixed during query movement. The exact-arithmetic guarantee and empirical floating-point slack do not cover changing banks, downstream layers, general transformer internals, or correctness of the requested new facts. Results do not establish a runtime advantage or general continual-learning safety.

Reproduce from `visuaml-client/voxel-replay` with `python -m unittest discover -s tools -p test_query_certificate_adversary.py` and `python tools/bench_query_certificate_adversary.py evidence/local-x6-hybrid.pt <output>`. The [receipt](../../visuaml-client/voxel-replay/evidence/local-query-certificate-adversarial.json) contains seed-level counts, bounds, timings and input hashes.
