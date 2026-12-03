# Continuous-value bounds on GPT-2 attention heads

The [protocol](GPT2_ATTENTION_BOX_PROTOCOL.md), library primitive and runner were committed as `44be329` before the local run. For three prompts, we inspected three heads in each of three layers of the local pretrained GPT-2 checkpoint: 27 head reads in total. Each read was projected onto the output-projection/unembedding direction associated with the full model's two leading next-token candidates, and its sign was chosen so the clean head contribution was nonnegative.

| Query and per-key relative movement | Head reads | Positive lower bound | Projected-gradient search flipped head contribution | Bound-certified reads flipped |
| ---: | ---: | ---: | ---: | ---: |
| 2% | 27 | 21 | 4 | 0 |
| 10% | 27 | 7 | 14 | 0 |
| 25% | 27 | 3 | 22 | 0 |

The attack begins at a seeded random perturbation and retains its best of 12 optimization steps. Failure to flip does not certify a read: the search is not exhaustive. No sampled score fell below the lower bound. At the 10% setting, we injected the search result into GPT-2's native eager attention computation for every head read. The reconstructed versus native head contribution differed by at most 7.63e-6 both before and after injection; no final greedy next token changed among these 27 injections. The latter is a separate diagnostic and is not a guarantee over the whole perturbation ball.

The new [continuous-value primitive](../../visuaml-client/backend/visuaml/fast_weights/attention_bounds.py) brackets the minimum softmax expectation over independent logit intervals using a monotone sign test. Its unit suite checks continuous values against all corners of 25 four-record boxes, tests fixed and invalid intervals, and covers extreme logits. In exact arithmetic, the lower bracket and joint query/key dot-product bounds cover all independent movements in the stated balls, with values fixed. The implementation uses floating point; the 1e-4 margin is not a formal rounding certificate.

The head's direct projection is not the actual final logit margin: output bias, residual stream, normalization, other heads, and subsequent blocks matter. This small targeted result does not establish full-model prediction stability, factual correctness, independent replication, or continual-learning safety. It applies to one GPT-2 checkpoint, three authored prompts, fixed values, and the declared head sites. At larger allowed movement the bound becomes less informative.

Reproduce from `visuaml-client/voxel-replay`, with `visuaml-client/backend` and the compatible isolated Transformers package on `PYTHONPATH`, using `python -m unittest discover -s tools -p test_attention_bounds.py` and `python tools/bench_gpt2_attention_box.py <local-gpt2-checkpoint> <output>`. The [receipt](../../visuaml-client/voxel-replay/evidence/local-gpt2-attention-box.json) records each case and native injection.
