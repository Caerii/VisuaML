# Broader checks improve the stronger edit on fresh streams

The [protocol](RANK_ONE_MULTIVIEW_PROTOCOL.md) was committed as `f4a8125`
before this run. Checking the original rank-one edit against four calibration
views instead of one improved held-out all-record accuracy in each of the three
synthetic checkpoints, while retaining most edits and taking less stream-loop
time than rebuilding after every write in this run.

| Policy | Joint held-out reads | Accepted writes / 576 | Prefills | Verification reads | Stream-loop seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rank-one, one view | 1,658 / 1,728 (96.0%) | 546 | 102 | 31,192 | 1.18 |
| Rank-one, four views | 1,697 / 1,728 (98.2%) | 521 | 127 | 82,390 | 1.28 |
| Rebuild every write | 1,706 / 1,728 (98.7%) | — | 648 | — | 1.67 |
| Exact versioned retrieval | 1,728 / 1,728 (100%) | — | — | — | 0.47 |

The four-view policy improved joint reads by 11, 11 and 17 out of 576 for the
three checkpoint seeds respectively. Its extra checks rejected more proposed
edits, resulting in 25 more prefills than one-view verification. These counts
describe separate policy trajectories: they do not alone identify which
additional rejections caused the held-out improvement. More than 2.6 times as
many verification reads were charged, although observed stream-loop time rose
only about 8% in this short CPU run. Fixture generation and model loading were
outside the timed loop; extra model encodings were included.

This is an encouraging accuracy-cost tradeoff relative to rebuilding, but not a
demonstration that editing beats exact retrieval: retrieval was both exact and
faster on this small in-process versioned store. Nor does it establish
continual learning in a language model. Reads within a stream are correlated,
and the three checkpoint seeds are too few to make a broad statistical claim.
The calibration and held-out views were generated from the same synthetic family;
testing different shifts and workloads remains necessary.

The [receipt](../../visuaml-client/voxel-replay/evidence/local-rank-one-multiview-stream.json)
contains per-checkpoint outcomes and input hashes. Reproduce in the
[locked uv environment](UV_RESEARCH_ENVIRONMENT.md), from `visuaml-client/voxel-replay`:
`uv run --project ../.. --locked --group research python tools/bench_rank_one_multiview_stream.py evidence/local-x6-hybrid.pt <output>`.
