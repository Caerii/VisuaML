# Stronger unseen perturbations expose a recall bottleneck

The [protocol](RANK_ONE_SHIFT_PROTOCOL.md) was committed as `031f778` before
the run. The held-out query directions were identical in each pair, but their
input perturbation magnitudes increased from 0.65, 1.25, 1.60 to 2, 3, 4. The
source and calibration views stayed unchanged. Checks confirmed identical
aggregate write, failure, and prefill counts within each ordinary/strong pair.

| Policy | Ordinary joint recall | Strong-shift joint recall | Strong-shift current written fact | Strong-shift untouched facts all correct |
| --- | ---: | ---: | ---: | ---: |
| Rank-one, one checked view | 1,599 / 1,728 (92.5%) | 826 / 1,728 (47.8%) | 1,523 / 1,728 | 1,060 / 1,728 |
| Rank-one, four checked views | 1,660 / 1,728 (96.1%) | 883 / 1,728 (51.1%) | 1,565 / 1,728 | 1,071 / 1,728 |
| Rebuild every write | 1,710 / 1,728 (99.0%) | 1,055 / 1,728 (61.1%) | 1,593 / 1,728 | 1,206 / 1,728 |
| Exact versioned retrieval | 1,728 / 1,728 (100%) | 1,728 / 1,728 (100%) | 1,728 / 1,728 | 1,728 / 1,728 |

Four-view checking again improved joint recall over one-view checking on all
three checkpoints, but neither was reliable under this shift. Even rebuilding
from the authoritative values failed many strong-shift reads. Thus the result
cannot be explained solely by whether an edit was accepted: the model's
addressing and readout under changed inputs are also a limiting factor. The
untouched-facts column requires all eleven untouched facts to be correct; it is
not a per-fact accuracy. The strong-shift joint result after rebuild varied from
342 to 359 of 576 reads across the three checkpoint seeds.

The input magnitudes are not distances in the final normalized address space.
This intervention probes one synthetic nuisance family; it does not establish
the cause of errors or predict performance on actual language-model inputs.
The shift conditions reuse directions and streams, making the comparison paired,
but the receipt contains aggregated counts rather than per-event paired error
records. Retrieval bypasses the neural query encoder and uses the exact record
identifier, so it tests the practical value of an exact key-value baseline, not
the same noisy query-recognition problem. Per-stream fixture generation and
checkpoint loading were excluded from the measured times.

The [receipt](../../visuaml-client/voxel-replay/evidence/local-rank-one-shift-stream.json)
contains the per-seed results, timings and hashes. Reproduce with the
[locked uv environment](UV_RESEARCH_ENVIRONMENT.md), from `visuaml-client/voxel-replay`:
`uv run --project ../.. --locked --group research python tools/bench_rank_one_shift_stream.py evidence/local-x6-hybrid.pt <output>`.
