# Partial nuisance suppression exposes a tradeoff

The [protocol](SOFT_ADDRESS_STREAM_PROTOCOL.md) was committed as `6dbfb4c`
before the run. Across 1,728 joint held-out reads per condition, progressively
suppressing learned nuisance directions improved the tested familiar strong
shift and worsened the deliberately orthogonal novel shift:

| Suppression | Ordinary | Strong familiar | Strong novel | Accepted writes / 576 |
| --- | ---: | ---: | ---: | ---: |
| 0% | 1,675 | 823 | 920 | 498 |
| 25% | 1,701 | 1,258 | 742 | 527 |
| 50% | 1,692 | 1,544 | 549 | 522 |
| 75% | 1,702 | 1,646 | 314 | 517 |
| 100% | 1,673 | 1,662 | 212 | 500 |

Raw-address rebuilding obtained 1,697, 957 and 1,072 respectively; exact-key
retrieval obtained 1,728 in each. Random projection obtained 1,371, 393 and
420. The combined results do not establish an optimal suppression strength:
the right choice depends on future shifts and must be tested independently.
The methods follow different accepted-write trajectories. The artificial
four-dimensional nuisance family, known pairings and fixed rank make this a
controlled example, not a general theorem or a language-model result. The novel
shift was deliberately chosen orthogonal to the training nuisance family.

Loop time for edit methods was 1.67–1.89 seconds, rebuild 2.05–2.14, and
exact retrieval 0.56–0.59; fitting and fixture generation were excluded and
the timings are exploratory CPU measurements. The retrieval baseline receives
true keys rather than distorted addresses.

The [receipt](../../visuaml-client/voxel-replay/evidence/local-soft-address-stream.json)
contains per-seed outcomes and hashes. Reproduce in the locked uv environment
from `visuaml-client/voxel-replay` with `uv run --project ../.. --locked --group research python tools/bench_soft_address_stream.py evidence/local-x6-hybrid.pt <output>`.
