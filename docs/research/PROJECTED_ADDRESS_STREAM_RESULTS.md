# Learned addresses help edits under familiar shifts, but hurt under a new one

The [protocol](PROJECTED_ADDRESS_STREAM_PROTOCOL.md) was committed as
`0d528f2` before the run. A projection learned from paired encoded addresses of
keys 0–15 was applied to the actual synthetic hybrid model's source and query
addresses while it performed repeated versioned writes on keys 16–31.

| Method | Ordinary known nuisance | Strong known nuisance | Strong novel nuisance | Accepted writes / 576 |
| --- | ---: | ---: | ---: | ---: |
| Raw addresses + edits | 1,671 / 1,728 (96.7%) | 902 / 1,728 (52.2%) | 899 / 1,728 (52.0%) | 521 |
| Learned projection + edits | 1,658 / 1,728 (95.9%) | 1,649 / 1,728 (95.4%) | 354 / 1,728 (20.5%) | 501 |
| Random projection + edits | 1,338 / 1,728 (77.4%) | 421 / 1,728 (24.4%) | 438 / 1,728 (25.3%) | 327 |
| Raw-address rebuild | 1,717 / 1,728 (99.4%) | 1,073 / 1,728 (62.1%) | 1,073 / 1,728 (62.1%) | — |
| Exact-key retrieval | 1,728 / 1,728 (100%) | 1,728 / 1,728 (100%) | 1,728 / 1,728 (100%) | — |

Joint recall requires all 14 facts to be correct. On the strong known shift,
learned projections improved over raw addresses for each checkpoint: 566 vs
258, 536 vs 313, and 547 vs 331 of 576 reads. On the novel shift, they were
worse on every checkpoint: 103 vs 322, 104 vs 287, and 147 vs 290. Edit and
fallback counts match across shifts within each method because only held-out
queries changed; they differ across methods because their update trajectories
can differ. Learned-projection stream loops took about 2.0–2.2 seconds, versus
2.0–2.1 for raw edits, 2.4 for rebuild, and 0.6 for exact retrieval. Fitting
the projection, model loading and fixture generation were outside these short
CPU timings; each raw run also included multiplication by an identity matrix.

The experiment demonstrates transfer from paired address fitting to a
repeated-edit task under a synthetic known nuisance family. It also shows that
discarding directions can greatly worsen a deliberately different shift. It
does not isolate the exact cause of that degradation. Projection-training key
IDs were held out from evaluation, but the underlying pretrained model saw the
full key vocabulary in its original training. The experiment supplies paired
identities and the nuisance rank, and uses artificial subspaces rather than
language. Exact retrieval receives the true key, while model reads receive
distorted addresses; this is a useful engineering control but not an equal-input
recognition comparison. No conclusion about editing real language models follows
from this result.

The [receipt](../../visuaml-client/voxel-replay/evidence/local-projected-address-stream.json)
contains per-checkpoint results and hashes. Reproduce with the
[locked uv environment](UV_RESEARCH_ENVIRONMENT.md), from `visuaml-client/voxel-replay`:
`uv run --project ../.. --locked --group research python tools/bench_projected_address_stream.py evidence/local-x6-hybrid.pt <output>`.
