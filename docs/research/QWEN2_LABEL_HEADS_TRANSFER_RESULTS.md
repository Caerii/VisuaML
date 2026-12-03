# Frozen label-head transfer to new phrasings

The [protocol](QWEN2_LABEL_HEADS_TRANSFER_PROTOCOL.md) and runner were committed as `02aae8f` before the local run. The selected heads and matched controls were frozen from the prior [discovery experiment](QWEN2_LABEL_HEAD_DISCOVERY_RESULTS.md). We evaluated eight new records across four sentence templates on the same Qwen2.5-0.5B checkpoint. Each `code`/`color` prompt pair differed at exactly one token; all eight cases met the predeclared contrast-eligibility rule.

| Transplant | Median normalized contrast change, selected heads | Median, matched controls | Selected exceeds control |
| --- | ---: | ---: | ---: |
| Color head reads into code prompt | 0.506 | 0.0080 | 8/8 |
| Code head reads into color prompt | 0.205 | 0.0021 | 8/8 |

Both comparisons met the declared 75% descriptive criterion. The first fraction measures how much of the clean color-versus-code target contrast the transplant introduces; the second measures how much the reverse transplant removes. These are logit-contrast ratios, not probabilities or uniquely attributed fractions of a circuit, and may fall outside [0, 1]. Self-transplants reproduced native final logits exactly at recorded precision.

The clean code prompt had the requested token as its greedy first token in 0/8 cases; the selected color-into-code transplant did so in 5/8, compared with 0/8 for the control. The clean color prompt had it greedy in 5/8. Replacing the selected color head reads with code reads lowered the measured contrast but left the target greedy in 5/8; the matched reverse control also left it greedy in 5/8. Thus the reverse contrast effect did not demonstrate an answer-level reversal.

This provides a prospective within-checkpoint test on new wordings, after discovery on a different template. The eight examples remain synthetic registry records, and the target is a first-token contrast against the original code prompt's greedy token. Donor activations depend on the entire donor computation; the results do not show that these heads directly attend to the label, that their effects are independent, or that a practical edit preserves unrelated behavior. One fixed control and one model cannot establish a unique circuit or broad transfer. The [receipt](../../visuaml-client/voxel-replay/evidence/local-qwen2-label-heads-transfer.json) contains every prompt and both intervention directions.

Reproduce from `visuaml-client/voxel-replay`, with the compatible isolated Transformers environment and local backend on `PYTHONPATH`: `python tools/bench_qwen2_label_heads_transfer.py <checkpoint> evidence/local-qwen2-label-head-discovery.json <output>`.
