# Causal isolation of earlier attention positions

The [protocol](QWEN2_POSITION_CAUSALITY_PROTOCOL.md) and runner were committed as `e36688b` before the local CPU run. We perturbed a last-position query and its shared key bank, then independently restored either earlier attention outputs, the last attention output, or all attention outputs before the layer's output projection. The four arms ran through native Qwen2.5-0.5B float32. Three new prompts, three layers and three selected query heads gave 27 correlated cases per dose.

| Movement | Layer | Earlier-only effects above 1e-5 | Earlier gradient correct sign | Median absolute earlier-only margin effect | Median absolute last-only effect |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10% | 3 | 9/9 | 9/9 | 0.02968 | 0.02231 |
| 10% | 11 | 9/9 | 9/9 | 0.00244 | 0.00467 |
| 10% | 23 | 0/9 | not applicable | 0 | 0.00667 |
| 25% | 3 | 9/9 | 9/9 | 0.06940 | 0.05057 |
| 25% | 11 | 9/9 | 9/9 | 0.01125 | 0.00405 |
| 25% | 23 | 0/9 | not applicable | 0 | 0.01476 |

At 10%, all 18 eligible lower-layer earlier-only effects had the sign predicted by the earlier-position gradient, meeting the predeclared descriptive criterion. Restoring all attention outputs reproduced the entire clean final-logit vector exactly at recorded precision. Gradient-forward parity and the expected zero earlier-only effect in the last layer also matched exactly.

The effects are not necessarily additive: at layer 3, median absolute nonadditive remainder was 0.00112 at 10% and 0.01681 at 25%. The full intervention changed the greedy next token in 4/27 cases at 10% and 5/27 at 25%. Earlier-only restoration arms changed it in 5/27 at both doses; last-only arms changed it in 2/27 and 4/27 respectively. Those counts can overlap and do not measure answer correctness.

This is a causal test of where an effect travels within this model under these specific intermediate activations. Restoring attention outputs after the attention operation is a controlled intervention, not necessarily an attainable change in text, weights, or an ordinary editing workflow. Cases share one checkpoint and three prompts, so they are not independent tasks. The gradient uses the target logit contrast and clean activations, and its sign match does not establish a bound, generalization, safe continual learning, or improved answers.

Reproduce from `visuaml-client/voxel-replay`, with the compatible isolated Transformers environment and local backend on `PYTHONPATH`, using `python -m unittest discover -s tools -p test_qwen2_attention_position_causality.py` and `python tools/bench_qwen2_attention_position_causality.py <checkpoint> <output>`. The [receipt](../../visuaml-client/voxel-replay/evidence/local-qwen2-attention-position-causality.json) records every causal arm.
