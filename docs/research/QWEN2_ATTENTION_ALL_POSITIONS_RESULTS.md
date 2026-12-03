# All-position attention sensitivity on Qwen

The [protocol](QWEN2_ATTENTION_ALL_POSITIONS_PROTOCOL.md) and runner were committed as `cf850ae` before this fresh-prompt follow-up. The preceding [diagnostic](QWEN2_ATTENTION_PREDICTION_DIAGNOSTIC.md) showed that changing a shared key bank can affect earlier positions omitted by a final-position-only estimate. Here the full predictor uses the gradient of the actual clean winner-versus-runner-up logit margin and the observed attention-read changes at every position and head. The final-position and direct-lens comparators use only the final read.

| Relative movement | Eligible cases | All-position gradient correct sign | Final-position gradient correct sign | Direct lens correct sign |
| ---: | ---: | ---: | ---: | ---: |
| 2% | 27 | 27 | 19 | 18 |
| 10% | 27 | 27 | 15 | 14 |

All eligible predictions were nonzero. At 10%, the all-position gradient reached the predeclared criterion: at least 90% correct signs and a lead of at least 10 percentage points over the final-position approximation. The per-layer 10% counts were 9/9 versus 2/9 at layer 3, 9/9 versus 4/9 at layer 11, and 9/9 versus 9/9 at the last layer. Earlier-position attention outputs changed in every case. These observations support the proposed missing-path explanation in this sample; they do not by themselves prove a universal mechanism.

Median absolute full-gradient prediction error was 0.0000265 at 2% and 0.000781 at 10%. The corresponding final-position errors were 0.000469 and 0.00770; direct-lens errors were 0.00343 and 0.0262. These error figures use different predictor scales and describe this fixed token-margin task. No original greedy token or original top-two ordering changed. Gradient-forward parity, no-edit shams and unchanged outside-group reads matched exactly at recorded precision.

The all-position method is a privileged, target-local first-order estimate: it requires a backward pass for the chosen full-model token contrast and uses the actual changed intermediate attention reads. Its good agreement is not an end-to-end certificate or evidence of speed, improved answer quality, safe edits, or general transfer. This was one Qwen checkpoint, three fresh authored prompts and 27 correlated head/layer sites, with one direction per site; the follow-up was motivated by the first diagnostic.

Reproduce from `visuaml-client/voxel-replay`, with the compatible isolated Transformers environment and local backend on `PYTHONPATH`, using `python -m unittest discover -s tools -p test_qwen2_attention_all_positions.py` and `python tools/bench_qwen2_attention_all_positions.py <checkpoint> <output>`. The [receipt](../../visuaml-client/voxel-replay/evidence/local-qwen2-attention-all-positions.json) contains the per-case margins and predictions.
