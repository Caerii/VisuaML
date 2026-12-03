# Where the registry-label effect travels

The [protocol](QWEN2_LABEL_RESIDUAL_TRANSFER_PROTOCOL.md) and runner were committed as `ce87c02` before the local CPU run. For eight fresh-pair cases from the earlier label experiment, the `code` and `color` prompts differed by exactly one token. We transplanted the `color` prompt's residual state into the `code` prompt at the label position, at successive Qwen2.5-0.5B block boundaries. The measured contrast is the current-value token's logit minus the clean `code` prompt's greedy first-token logit.

| Boundary before block | Median fraction of clean color-versus-code contrast recovered by label-only patch | Label-only patch makes current token greedy | Whole-suffix donor makes current token greedy |
| ---: | ---: | ---: | ---: |
| 0 | 1.000 | 6/8 | 6/8 |
| 6 | 0.970 | 5/8 | 6/8 |
| 12 | 0.845 | 4/8 | 6/8 |
| 18 | 0.144 | 0/8 | 6/8 |
| 24, before final norm | 0 | 0/8 | 6/8 |

The fraction is `(patched margin - code margin) / (color margin - code margin)` per case, summarized by the median; all eight denominators exceeded 1e-5. It can in principle be negative or exceed one, so it is not a probability or a share of uniquely attributed computation. A whole-suffix donor replaces every residual position from the label onward, a much stronger intervention.

All controls matched exactly at recorded precision: earlier causal-prefix residuals agreed, self and unchanged earlier-position patches reproduced code logits, whole-suffix patches reproduced color logits at every boundary, and the boundary-0 label-only patch reproduced color logits. At boundary 24 the final normalization and output projection act independently on positions, so changing only the earlier label position cannot change the final-position logits. The observed decline is consistent with information from the label being written into later-position states as computation proceeds; it does not uniquely identify which layers, heads, or pathways perform that relay.

This is a post-hoc activation-transplant study on one model and eight related synthetic prompts. A donor activation is not a normal text or weight edit. The test scores a first-token contrast against the original `code` top token, which was whitespace in the prior experiment; it does not establish later-answer correctness, a unique causal decomposition, or a general learning law. The [receipt](../../visuaml-client/voxel-replay/evidence/local-qwen2-label-residual-transfer.json) records each patch and its native output.

Reproduce from `visuaml-client/voxel-replay`, with the compatible isolated Transformers environment and local backend on `PYTHONPATH`, using `python -m unittest discover -s tools -p test_qwen2_label_residual_transfer.py` and `python tools/bench_qwen2_label_residual_transfer.py <checkpoint> evidence/local-qwen2-registry-label-effect.json <output>`.
