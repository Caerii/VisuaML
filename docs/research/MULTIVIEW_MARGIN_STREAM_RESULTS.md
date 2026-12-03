# More views improve recall, at a cost

The [protocol](MULTIVIEW_MARGIN_STREAM_PROTOCOL.md) and runner were committed as
`232e6fe` before this experiment. On 72 fresh synthetic streams, checking or
fitting against more views improved joint held-out accuracy over the one-view
margin edit, but neither met the prospective cost criterion.

| Policy | Joint held-out reads | Latent writes / 576 | Prefills | Stream-loop seconds |
| --- | ---: | ---: | ---: | ---: |
| Original rank-one + fallback | 1,656 / 1,728 (95.8%) | 535 | 113 | 1.19 |
| Margin, one calibration view | 1,316 / 1,728 (76.2%) | 297 | 351 | 3.96 |
| Fit one view, check four | 1,637 / 1,728 (94.7%) | 103 | 545 | 4.61 |
| Fit and check four views | 1,543 / 1,728 (89.3%) | 236 | 412 | 9.41 |
| Rebuild every write | 1,719 / 1,728 (99.5%) | — | 648 | 1.65 |
| Exact versioned retrieval | 1,728 / 1,728 (100%) | — | — | 0.45 |

Each held-out read counts only when all 14 facts are correct. Extra checking
rejected 250 of 353 proposals that passed the original checks; this caused many
more rebuilds, which contributed to its improved overall accuracy. Its accepted
edits were jointly correct on 226 of 309 held-out reads. Four-view fitting
accepted more edits and had 530 correct of 708 reads after edits. These are
different policy trajectories, not a controlled estimate of the causal effect
of calibration count on a fixed set of accepted edits.

The four-view solver spent 7.26 seconds in proposal construction and did not
converge on 18 of 576 writes; one-view fitting did not converge on 10. A
non-converged solve falls back and is not proof that no feasible edit exists.
The check-four policy tests the first dose that passes the original checks and
then rebuilds if it fails the extra views; it does not try larger doses after
that rejection. Four-view fitting tests doses against all views. This asymmetry
limits interpretation of the two approaches. The generated calibration noise is
prepared before the timed stream loops, while model encoding of extra views is
included; timing does not include data generation or model loading and is not a
production benchmark.

Additional views are consistent with better protection against the observed
generalization failure, but this test does not establish a general law or prove
why performance improved. Rebuild and in-process retrieval both remained more
accurate and faster on this small CPU workload. The synthetic checkpoints do not
establish that the technique works in a language model; three trained seeds and
correlated repeated reads also do not justify treating 1,728 reads as independent
statistical samples.

The [receipt](../../visuaml-client/voxel-replay/evidence/local-multiview-margin-stream.json)
records each checkpoint and policy. Reproduce with the
[locked uv environment](UV_RESEARCH_ENVIRONMENT.md), from `visuaml-client/voxel-replay`:
`uv run --project ../.. --locked --group research python tools/bench_multiview_margin_stream.py evidence/local-x6-hybrid.pt <output>`.
