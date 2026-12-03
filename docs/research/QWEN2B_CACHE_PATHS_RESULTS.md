# Attention history and recurrent state make different contributions to recall

The [frozen runner](../../visuaml-client/voxel-replay/tools/bench_qwen2b_cache_paths.py)
at `1867f96` reuses the eight cases from the
[write-coverage experiment](QWEN2B_WRITE_COVERAGE_RESULTS.md). It copies native
records from the same-length corrected-text prefix into the old cache. Its
attention interventions replace either all full-attention keys and values at
the notebook's two code tokens or the full prefix history in those layers.
Recurrent interventions copy the fast-weight matrices, the short convolution
buffers, or both, across all eighteen recurrent layers. The full-attention
history spans six layers and includes the prefix after the notebook code.

| Donor state copied | Exact completion | Exact direct question | Exact archive | Exact country | All four |
| --- | ---: | ---: | ---: | ---: | ---: |
| None | 0/8 | 0/8 | 8/8 | 8/8 | 0/8 |
| Notebook-token attention | 3/8 | 3/8 | 8/8 | 8/8 | 2/8 |
| Full attention history | 8/8 | 5/8 | 8/8 | 8/8 | 5/8 |
| Both recurrent buffers | 0/8 | 0/8 | 8/8 | 8/8 | 0/8 |
| Notebook-token attention and both recurrent buffers | 7/8 | 4/8 | 4/8 | 8/8 | 2/8 |
| Full attention history and both recurrent buffers | 8/8 | 6/8 | 8/8 | 8/8 | 6/8 |
| Convolution buffers only | 0/8 | 0/8 | 8/8 | 8/8 | 0/8 |
| Recurrent matrices only | 0/8 | 0/8 | 8/8 | 8/8 | 0/8 |
| Rebuild from corrected text | 8/8 | 5/8 | 8/8 | 8/8 | 5/8 |

Full attention history with the old recurrent state matched every rebuilt
correctness label. Narrowing the attention write to the notebook tokens lost
five exact completions and two exact direct answers. Adding recurrent buffers
to that narrow write restored four additional completions, but only three of
the seven correct completions also preserved both guards. Only two of the
four correct direct answers preserved both guards, compared with three of
three for the notebook-token attention write alone. This establishes a
context-dependent contribution from the recurrent state on these mixed
caches. It leaves open which positions in the full attention history supply
the missing information and how small a sufficient write can be.

The recurrent-only arm improved the expected first token's logit margin
over the strongest alternative in all eight cases for both wordings.
The median improvements were +1.34 logits for completion and +1.09 for
the direct question, despite no exact recalls. When added to the narrow
attention write, the recurrent buffers raised the completion margin by a
median +0.38 and lowered the archive margin by a median −0.66. Full attention
history with the old recurrent state and corrected-text rebuilding also
gave different margins despite identical correctness labels. This
distinguishes downstream influence from the thresholded outcome of
generating the full expected answer.

For all eight cases, the joint full-attention and recurrent row matched
every donor cache tensor bit for bit before decoding. Its generated tokens
matched the separately decoded corrected-text cache on 31 of 32 probes. On
Chile's direct question, the batch gave the expected two tokens with a
first-token margin of +0.0625. The single-cache run had a zero first-token
margin and chose a different continuation. This extra exact answer is a
batch-sensitive result, with no evidence that combining pathways improves
on an identical cache. The notebook-token attention arm reproduced every
token sequence from the prior batched write-coverage run.

These interventions use answer-bearing donor caches in one checkpoint and
one reused task family. Full history includes all prefix attention records,
so its success is a sufficiency test, not a selective storage localization.
The guards cover two old answers, and the experiment does not test general
retention or the cost of independently constructing equivalent state.

The [CUDA receipt](../../visuaml-client/voxel-replay/evidence/local-qwen2b-cache-paths-cuda.json)
records all probe tokens and margins. Reproduce with the previous 2B CUDA
Torch and locked Transformers environment. Run
`tools/bench_qwen2b_cache_paths.py <checkpoint> evidence/local-qwen2b-write-coverage-cuda.json <output> --device cuda`
from the replay directory.
