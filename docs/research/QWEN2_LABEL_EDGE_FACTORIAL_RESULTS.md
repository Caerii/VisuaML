# Factorial decomposition of label-attention edges

The [protocol](QWEN2_LABEL_EDGE_FACTORIAL_PROTOCOL.md) and runner were committed as `65a4ee0` before replaying the same eight records. For each `color` and `code` prompt we measured every subset of the three frozen label-edge removals, then averaged each edge's incremental effect over all six possible removal orders. These order-averaged values sum to the observed three-edge effect for each case; they are specific to this intervention and are not unique natural causal shares.

| Context | Edge | Median single-edge normalized removal | Median order-averaged normalized removal |
| --- | --- | ---: | ---: |
| color | layer 14, head 7 | +0.0496 | +0.0549 |
| color | layer 10, head 12 | +0.0139 | +0.0167 |
| color | layer 18, head 1 | -0.000078 | -0.000070 |
| code | layer 14, head 7 | -0.1394 | -0.1464 |
| code | layer 10, head 12 | -0.1016 | -0.0999 |
| code | layer 18, head 1 | -0.000073 | -0.000090 |

The two earlier heads accounted for most of this particular direct-edge intervention. The layer-18 head's order-averaged absolute contribution was at most 0.000230 in either context, although its whole-head donor transplant had scored strongly during the earlier discovery. That difference is consistent with its output carrying information through routes other than its own direct edge to the label; it does not identify those routes or imply the head is unimportant.

Removing all three edges had median normalized effects of +0.0786 in `color` and -0.2346 in `code`. Median absolute differences between the combined effect and the sum of single-edge effects were 0.00533 and 0.0138 respectively, showing interactions under this intervention. These are normalized logit contrasts, not percentages of a uniquely separable circuit. The maximum prior-margin replay discrepancy was zero, the edge-read formula discrepancy was 7.16e-7, and order-averaged contributions summed to the full effect within 5.56e-17.

This is a descriptive decomposition on the same one-model, eight-prompt synthetic fixture. The three selected heads were discovered for a different whole-head transplant, the controls were assessed in the preceding study, and deleting attention edges creates an intervention that may be off distribution. There is no evidence here of complete-answer improvement, cross-model generalization or safe continual learning. The [receipt](../../visuaml-client/voxel-replay/evidence/local-qwen2-label-edge-factorial.json) records all 128 native subset/context/case evaluations.

Reproduce from `visuaml-client/voxel-replay`, with the compatible isolated Transformers environment and local backend on `PYTHONPATH`, using `python -m unittest discover -s tools -p test_qwen2_label_edge_factorial.py` and `python tools/bench_qwen2_label_edge_factorial.py <checkpoint> evidence/local-qwen2-label-heads-transfer.json evidence/local-qwen2-label-head-discovery.json evidence/local-qwen2-label-attention-edges.json <output>`.
