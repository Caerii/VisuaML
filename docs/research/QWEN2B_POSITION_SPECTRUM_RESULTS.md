# Where the Qwen 2B update persists in attention history

The [frozen runner](../../visuaml-client/voxel-replay/tools/bench_qwen2b_position_spectrum.py)
at `da793e8` splits the eight earlier Qwen 2B prefixes into four contiguous
regions. The regions contain 11 tokens before the notebook code, the two code
tokens, seven subsequent tokens up to the distractor, and fourteen distractor
tokens. Every intervention copies keys and values in both cache heads at the
specified positions in all six full-attention layers. Recurrent buffers
remain from the old cache. The region-only and region-removed interventions
probe sufficiency and contribution in two different background states.

| Donor positions copied | Exact completion | Exact direct question | Exact archive | Exact country |
| --- | ---: | ---: | ---: | ---: |
| None | 0/8 | 0/8 | 8/8 | 8/8 |
| Entire prefix | 8/8 | 5/8 | 8/8 | 8/8 |
| Only before code | 0/8 | 0/8 | 8/8 | 8/8 |
| Only code | 3/8 | 3/8 | 8/8 | 8/8 |
| Only the seven tokens after the code | 0/8 | 0/8 | 8/8 | 8/8 |
| Only distractor | 0/8 | 0/8 | 8/8 | 8/8 |
| Entire prefix except pre-code tokens | 8/8 | 5/8 | 8/8 | 8/8 |
| Entire prefix except code | 0/8 | 0/8 | 8/8 | 8/8 |
| Entire prefix except the seven tokens after the code | 3/8 | 3/8 | 8/8 | 8/8 |
| Entire prefix except distractor | 8/8 | 5/8 | 8/8 | 8/8 |

Both donor prefixes had exactly equal pre-code attention tensors. Therefore
copying everything except the distractor is numerically equivalent to copying
the nine tokens at and immediately after the code. That nine-token window
retained the full-history exact counts while copying 9/34 of the position
records. The seven post-code tokens were insufficient alone and improved
recall when added to the code tokens. This is joint sufficiency on these
eight cases. It does not establish that a smaller window fails, and the
factorial margin contrast varies by record and wording rather than showing
a uniformly positive interaction.

For each region, form a matrix with token positions as rows and the combined
layer, head, key/value, and feature indices as columns. The entries are
corrected-cache minus old-cache values. Stable rank is the squared Frobenius
norm divided by the squared largest singular value, with zero assigned to
the zero matrix.

| Region | Median difference norm | Median stable rank |
| --- | ---: | ---: |
| Before code | 0.00 | 0.00 |
| Code | 112.84 | 1.54 |
| Seven tokens after code | 62.49 | 1.44 |
| Distractor | 28.67 | 1.91 |

The distractor had the largest median stable rank, yet removing it left all
correctness labels unchanged. The seven-token region had lower stable rank
and changed exact recall when added to the code. This spectrum characterizes
the shape of cache-state changes for one choice of cut. It is not the
singular spectrum of the model's map from state to answers. Row counts
differ by region, and ranks depend on the chosen grouping and scaling.
The effect of truncating the leading singular directions has not been tested.

The appropriate next mathematical object is a reader-aware linearization or
intervention-response tensor, retaining query, output, and guard axes. A
singular-value cut then summarizes which perturbations can affect the
specified outputs locally. Evaluating the corresponding projected writes
through native generation would test whether the spectral summary preserves
behavior beyond those linear measurements.

The [CUDA receipt](../../visuaml-client/voxel-replay/evidence/local-qwen2b-position-spectrum-cuda.json)
contains region spans, singular values, margins, and generated tokens. The
case family is reused and the edits rely on native answer-bearing donors.
Reproduce locally with the previous CUDA Torch and locked Transformers
environment. Pass the 2B checkpoint,
`evidence/local-qwen2b-cache-paths-cuda.json`, and an output path to
`tools/bench_qwen2b_position_spectrum.py --device cuda`.
