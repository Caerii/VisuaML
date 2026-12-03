# Retrying did not recover more edits on fresh streams

The [protocol](MARGIN_RETRY_STREAM_PROTOCOL.md) was committed as `9492739`
before this run. The retry policy fitted its update using one calibration view,
then tested each allowed dose against the source and all four calibration views.
It was compared on the same fresh streams with the previous policy, which tested
extra views only after finding a dose that passed the original checks.

| Policy | Joint held-out reads | Accepted writes / 576 | Prefills | Verification reads | Stream-loop seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original rank-one | 1,646 / 1,728 (95.3%) | 539 | 109 | 31,332 | 1.26 |
| Original check-four | 1,631 / 1,728 (94.4%) | 110 | 538 | 59,766 | 5.07 |
| Retry all doses, check four | 1,631 / 1,728 (94.4%) | 110 | 538 | 116,970 | 5.07 |
| Fit and check four | 1,537 / 1,728 (88.9%) | 247 | 401 | 112,770 | 9.50 |
| Rebuild every write | 1,711 / 1,728 (99.0%) | — | 648 | — | 1.68 |
| Exact versioned retrieval | 1,728 / 1,728 (100%) | — | — | — | 0.48 |

Retrying did not improve either the accepted-write count or aggregate held-out
accuracy on these streams. Its verification-read count was 96% higher than the
earlier check-four policy; their observed wall times happened to be similar in
this short run. The aggregate equality does not establish a general equivalence
between the policies, nor explain why later doses did not help here. The
original rank-one and rebuild controls remained both more accurate and faster.

The previous verification-order limitation therefore does not explain away the
earlier result for this fresh sample. This experiment tests three dose caps and
one family of protected directions on synthetic memory models; other update
directions, dose schedules, model architectures, and real workloads remain open.
As before, the three held-out views are never used to construct or accept an
edit. Timing excludes fixture generation and model loading, and these small CPU
measurements should not be read as production latency estimates. Correlated
reads within streams are not independent trials.

The [receipt](../../visuaml-client/voxel-replay/evidence/local-margin-retry-stream.json)
contains per-checkpoint measurements and input hashes. Run with the
[locked uv environment](UV_RESEARCH_ENVIRONMENT.md), from `visuaml-client/voxel-replay`:
`uv run --project ../.. --locked --group research python tools/bench_margin_retry_stream.py evidence/local-x6-hybrid.pt <output>`.
