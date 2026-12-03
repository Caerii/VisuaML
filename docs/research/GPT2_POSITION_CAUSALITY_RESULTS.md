# GPT-2 replication of attention-position causal test

The [protocol](GPT2_POSITION_CAUSALITY_PROTOCOL.md) and runner were committed as `34efd0b` before the local CPU experiment. It uses the same three prompts as the prior [Qwen test](QWEN2_POSITION_CAUSALITY_RESULTS.md), but GPT-2's own tokenization, original top-two tokens, attention heads and relative layer choices. The perturbations are seeded in each model's representation and are not identical vectors across models.

| Movement | GPT-2 layer | Earlier-only effects above 1e-5 | Earlier gradient correct sign | Median absolute earlier-only margin effect | Median absolute last-only effect |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10% | 1 | 9/9 | 9/9 | 0.00285 | 0.00167 |
| 10% | 5 | 9/9 | 9/9 | 0.00212 | 0.00231 |
| 10% | 11 | 0/9 | not applicable | 0 | 0.00211 |
| 25% | 1 | 9/9 | 9/9 | 0.00728 | 0.00425 |
| 25% | 5 | 9/9 | 9/9 | 0.00703 | 0.01072 |
| 25% | 11 | 0/9 | not applicable | 0 | 0.00485 |

At 10%, all 18 eligible lower-layer earlier-only effects had the sign of the corresponding gradient estimate, meeting the predeclared descriptive criterion. Gradient-forward parity, full restoration of the clean final-logit vector, and the expected zero earlier-only effect in the final layer all matched exactly at recorded precision. No full interventions changed GPT-2's greedy next token in these cases.

The corresponding Qwen experiment also found earlier-only effects in all 18 tested nonfinal sites at 10%, with matching gradient signs and a zero final-layer control. This gives the hypothesized pathway a second pretrained architecture under matched prose, not an independent sample of prompts or a controlled measurement of architecture differences. Qwen's affected keys were shared by seven query heads, whereas GPT-2's were not; layer indices, token boundaries and target token contrasts also differ.

These are interventions on intermediate attention outputs, not necessarily realizable edits to a model's weights or text. The sign agreement uses a privileged gradient of the target margin. It is not a proof of general predictive accuracy, improved answers, a safe editing procedure, or continual learning. Cases share one checkpoint and three prompts and should not be treated as 27 independent tasks.

Reproduce from `visuaml-client/voxel-replay`, with the compatible isolated Transformers environment and local backend on `PYTHONPATH`: `python tools/bench_gpt2_attention_position_causality.py <local-gpt2-checkpoint> <output>`. The [receipt](../../visuaml-client/voxel-replay/evidence/local-gpt2-attention-position-causality.json) contains every intervention arm and numerical check.
