# All-position gradients select stronger Qwen interventions

The [protocol](QWEN2_ATTENTION_GRADIENT_EDITS_PROTOCOL.md) and runner were committed as `630d4b0` before the local CPU run. For each of three fresh prompts, two heads and three layers of Qwen2.5-0.5B, we intentionally tried to lower the clean winner-versus-runner-up next-token margin. The all-position and final-position directions use target-local gradients; the random direction does not. Each query and key vector has the same relative norm limit across arms. No selected key gradient was zero in these cases.

| Movement | Layer group | Direction | Median margin change | Median full-distribution TV | Original greedy token changed |
| ---: | --- | --- | ---: | ---: | ---: |
| 2% | Layers 3 and 11 | All positions | -0.1734 | 0.0329 | 0/12 |
| 2% | Layers 3 and 11 | Final position only | -0.0375 | 0.0146 | 0/12 |
| 2% | Layers 3 and 11 | Random | +0.00003 | 0.0016 | 0/12 |
| 10% | Layers 3 and 11 | All positions | -0.5769 | 0.1075 | 3/12 |
| 10% | Layers 3 and 11 | Final position only | -0.1091 | 0.0510 | 0/12 |
| 10% | Layers 3 and 11 | Random | +0.00014 | 0.0082 | 0/12 |

At 10%, the all-position arm achieved a larger margin decrease in 12/12 paired lower-layer cases against each comparator, and its median decrease exceeded both, meeting the predeclared descriptive criterion. At the final layer, all-position and final-position arms were identical in all six cases: median margin change -0.2288, median TV 0.0340, and 1/6 changed original greedy token at 10%. Both gradient-forward and no-op injection checks matched ordinary logits exactly at recorded precision.

The result turns the earlier causal observation into a local intervention-selection test: accounting for earlier-position paths can select a stronger direction for this known token contrast. It does **not** show a selective edit. The all-position direction changed the full distribution more, and the measured objective deliberately weakens the model's own preferred next token without checking answer correctness. The target-local gradients use a backward pass and privileged information; no runtime cost or break-even is measured. Cases share one checkpoint and three prompts, with one random direction each, so they do not establish transfer, safe continual learning, or better task performance.

Reproduce from `visuaml-client/voxel-replay`, with the compatible isolated Transformers environment and local backend on `PYTHONPATH`, using `python -m unittest discover -s tools -p test_qwen2_attention_gradient_edits.py` and `python tools/bench_qwen2_attention_gradient_edits.py <checkpoint> <output>`. The [receipt](../../visuaml-client/voxel-replay/evidence/local-qwen2-attention-gradient-edits.json) records each arm and its linear estimates.
