# Small answer-margin edits did not generalize

The [prospective protocol](MARGIN_PROTECTED_STREAM_PROTOCOL.md) and runner were
committed as `347669a` before the run. On 72 fresh synthetic streams from three
trained checkpoints, a protected edit optimized only to make the correct answer
win on two checked charts generalized substantially worse than the existing
edits to three additional charts. Every method saw the same events; each of the
1,728 scored reads requires all 14 facts to be correct simultaneously.

| Method | Joint held-out reads | Successful latent writes / 576 | Prefills | Total measured seconds |
| --- | ---: | ---: | ---: | ---: |
| Original rank-one + rebuild | 1,639 / 1,728 (94.8%) | 542 | 106 | 1.21 |
| Protected full-read + rebuild | 1,566 / 1,728 (90.6%) | 296 | 352 | 2.01 |
| Protected margin + rebuild | 1,285 / 1,728 (74.4%) | 296 | 352 | 4.07 |
| Rebuild every write | 1,705 / 1,728 (98.7%) | — | 648 | 1.78 |
| Exact versioned retrieval | 1,728 / 1,728 (100%) | — | — | 0.49 |

Thus the margin proposal failed the prespecified usefulness criterion. Its
solver converged on 570 of 576 proposals; six timed out and fell back. Of the
888 held-out reads after its accepted edits, 461 were jointly correct, versus
743 after the full-read protected method and 1,539 of 1,626 after the original
rank-one method. The observed maximum change to any protected source read was
4.5e-8. Protecting those reads and passing the source and calibration checks
therefore did not ensure reliable behavior in unseen contexts.

One plausible explanation is overfitting the two checked charts: a tiny positive
margin there can disappear after the address changes. This experiment does not
isolate that mechanism or establish that all margin approaches fail. In
particular, the margin policy enforces 0.01 on its two target reads before
clipping, whereas other answers are checked only after the proposed update, and
its optimization is restricted to a single protected address direction.
Trajectories can diverge after different accepted edits and rebuilds. The solver
checks numerical KKT conditions but does not produce a formal floating-point
certificate; non-convergence does not prove impossibility.

Timings include each policy's measured stream loop, verification and fallbacks,
but are short single-process CPU measurements, not a production latency or GPU
benchmark. Retrieval here uses a small in-process exact store; its advantage
cannot be extrapolated to a remote database or larger workloads. These are
synthetic models and facts, not a demonstrated update to an actual language
model. Total offset norm can exceed an individual dose because multiple accepted
updates accumulate; the stated caps apply to each proposal.

The [receipt](../../visuaml-client/voxel-replay/evidence/local-margin-protected-stream.json)
contains the per-checkpoint outcomes, timings and code and checkpoint hashes.
To reproduce, follow the [locked uv environment](UV_RESEARCH_ENVIRONMENT.md),
run `uv run --project ../.. --locked --group research python -m unittest discover -s tools -p test_margin_hybrid_stream.py`,
then `uv run --project ../.. --locked --group research python tools/bench_margin_hybrid_stream.py evidence/local-x6-hybrid.pt <output>`
from `visuaml-client/voxel-replay`.
