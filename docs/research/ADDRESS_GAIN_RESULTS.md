# Address nuisance gain controls synthetic shift sensitivity

The [protocol](ADDRESS_GAIN_PROTOCOL.md) was committed as `5ec40c7` before the
run. In each fixed-gain condition, the trained scalar that scales nuisance in
the address encoder was multiplied by the stated factor during both memory
construction and querying. The other learned weights were unchanged. The
ordinary and strong held-out conditions shared events and query directions;
write and fallback counts matched within every fixed-gain pair.

| Nuisance gain | Four-view edit: ordinary joint | Four-view edit: strong joint | Edit writes accepted / 576 | Rebuild: strong joint |
| --- | ---: | ---: | ---: | ---: |
| 1.0 × trained | 1,677 / 1,728 (97.0%) | 906 / 1,728 (52.4%) | 510 | 1,026 / 1,728 (59.4%) |
| 0.5 × trained | 1,700 / 1,728 (98.4%) | 1,595 / 1,728 (92.3%) | 544 | 1,683 / 1,728 (97.4%) |
| 0.25 × trained | 1,711 / 1,728 (99.0%) | 1,684 / 1,728 (97.5%) | 551 | 1,714 / 1,728 (99.2%) |
| Approximately zero | 1,728 / 1,728 (100%) | 1,728 / 1,728 (100%) | 554 | 1,728 / 1,728 (100%) |

Exact versioned retrieval was correct on all 1,728 reads in both shifts. Strong
edit recall rose at each gain reduction for each checkpoint; the three seed
counts at full gain were 286, 293, and 327 of 576, and at quarter gain were
564, 562, and 558. On these short CPU loops, edit conditions took 1.04–1.26
seconds total, rebuild conditions 1.40–1.49 seconds, and retrieval about 0.4
seconds; model loading and fixture generation were excluded.

This is a controlled causal intervention on the synthetic encoder: reducing its
specified nuisance coefficient improved recall under the tested perturbations.
It does not establish a general law of learning or show that a model can infer
which real-world variations are irrelevant. Here the model already receives a
separate clean key embedding and an explicitly identified nuisance input. At
approximately zero gain, it effectively ignores the synthetic perturbation and
uses that clean key; the result is an oracle-like diagnostic, not a practical
solution for extracting entity identity from language. Editing trajectories
differ across gain values, so the totals are not a paired estimate of one
fixed edit's improvement. The shift is one synthetic family, and correlated
reads and three trained seeds limit statistical generalization.

The [receipt](../../visuaml-client/voxel-replay/evidence/local-address-gain-stream.json)
contains all policies, checkpoint-level results and hashes. Reproduce in the
[locked uv environment](UV_RESEARCH_ENVIRONMENT.md), from `visuaml-client/voxel-replay`:
`uv run --project ../.. --locked --group research python tools/bench_address_gain_stream.py evidence/local-x6-hybrid.pt <output>`.
