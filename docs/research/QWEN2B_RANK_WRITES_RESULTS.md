# A global rank-two write outperforms a partitioned write on fresh facts

The [frozen runner](../../visuaml-client/voxel-replay/tools/bench_qwen2b_rank_writes.py)
at `4185187` used eight new code pairs and a new distractor. It keeps the
position-matched questions and the two-plus-seven-token window found in the
[position experiment](QWEN2B_POSITION_SPECTRUM_RESULTS.md). Each donor
difference is a matrix with nine token rows and 6,144 columns. The columns
combine the six attention layers, two cache heads, key and value fields, and
256 features. All eight examples passed alignment.

The global write truncates the SVD of this entire matrix. The partitioned
write takes one singular direction from the two code rows and one from the
seven later rows, then stacks the two truncated blocks. Both have matrix rank
two before casting the edited caches to native precision. The norm-matched
global arm scales the global rank-two write to the partitioned write's
Frobenius norm per case. All proposed writes use each test case's donor
cache and do not use test answer margins to select the directions.

| Write | Completion | Direct question | Archive | Country | All four | Median reconstruction error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| None | 0/8 | 0/8 | 8/8 | 8/8 | 0/8 | 131.46 |
| Full nine-token write | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 | 0.00 |
| Code-token rows only | 2/8 | 2/8 | 8/8 | 8/8 | 1/8 | 59.04 |
| Global rank one | 0/8 | 0/8 | 8/8 | 8/8 | 0/8 | 87.66 |
| Global rank two | 7/8 | 5/8 | 8/8 | 8/8 | 4/8 | 56.02 |
| Global rank two, norm matched | 1/8 | 3/8 | 8/8 | 8/8 | 1/8 | 56.93 |
| Partitioned rank two | 0/8 | 0/8 | 8/8 | 8/8 | 0/8 | 74.63 |
| Rebuild from corrected text | 8/8 | 8/8 | 7/8 | 7/8 | 6/8 | — |

The rank-two global truncation retained a median 81.2% of the donor
difference's squared Frobenius norm. The partitioned write retained 66.9%.
Matching the global write's norm to the partitioned arm reduced recall,
although the scaled global directions still recovered some answers the
partitioned directions missed. This supports a role for both direction
and dose in this comparison. It also shows that a causal token-region
boundary does not by itself supply a good rank allocation. A global
singular direction can span both regions, while a partitioned direction
is restricted to one. These results do not identify which singular vectors
or components are necessary for recall.

The full window replicated as a sufficient donor transplant on all four
probes in all eight new cases. The experiment compares immediate two-token
answer continuations, and some rank-two successes had small first-token
margins. The native readout used dense reconstructed cache writes after
forming the low-rank proposal, so this run provides no runtime or deployed
storage improvement claim. The donor already encodes the desired fact,
and the frozen window and intervention were tested in a single checkpoint.
The partitioned method uses causal localization as a structural prior.
It is not a fit to query sensitivity or a test of reader-weighted SVD.

The [CUDA receipt](../../visuaml-client/voxel-replay/evidence/local-qwen2b-rank-writes-cuda.json)
records per-case matrices' spectra, numerical ranks, norms, reconstruction
errors, and generated tokens. Run `tools/bench_qwen2b_rank_writes.py` with
the same CUDA Torch and locked Transformers setup. Pass the local 2B
checkpoint, `evidence/local-qwen2b-position-spectrum-cuda.json`, and an
output path, followed by `--device cuda`, from the replay directory.
