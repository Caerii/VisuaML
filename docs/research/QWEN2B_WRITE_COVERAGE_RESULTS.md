# Wider writes recover part of Qwen 2B notebook recall

The [frozen runner](../../visuaml-client/voxel-replay/tools/bench_qwen_recall_write_coverage.py)
at `f1416f4` tests whether the weak transferred footprint in the
[cross-checkpoint experiment](QWEN_RECALL_CROSS_CHECKPOINT_RESULTS.md)
can be improved by covering more of the notebook-code tokens' attention
records. It reuses eight aligned cases, the position-matched questions, and
the exact 2B checkpoint. Each partial cache receives native donor records
from the corrected-text cache. The model processes the same prefix and
distractor in both old and corrected conditions. The two old-fact probes
ask for the archive code and country.

| Cache arm | Copied scalars | Exact completion | Exact direct question | Exact archive | Exact country |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unedited | 0 | 0/8 | 0/8 | 8/8 | 8/8 |
| Frozen 0.8B footprint | 3,072 | 0/8 | 1/8 | 7/8 | 8/8 |
| All full-attention layers at notebook tokens | 12,288 | 3/8 | 3/8 | 8/8 | 8/8 |
| Early half of full-attention layers | 6,144 | 0/8 | 0/8 | 8/8 | 8/8 |
| Late half of full-attention layers | 6,144 | 0/8 | 1/8 | 8/8 | 8/8 |
| All notebook keys only | 6,144 | 0/8 | 0/8 | 8/8 | 8/8 |
| All notebook values only | 6,144 | 0/8 | 0/8 | 8/8 | 8/8 |
| All full-attention layers at distractor tokens | 12,288 | 0/8 | 0/8 | 8/8 | 8/8 |
| Rebuild from corrected text | — | 8/8 | 5/8 | 8/8 | 8/8 |

Both wordings succeeded with both guards for Belgium and Peru under the
wider notebook write. Austria succeeded on the direct question and Poland
on completion. Neither half recovered a completion. Neither keys nor
values alone recovered the new code under either wording. This establishes
partial sufficiency for the measured donor write. It does not prove that
each selected layer or record is necessary, or that early and late layers
contribute by the same mechanism. The offsite control copies the same
number of scalars at two different positions. The magnitudes of the actual
donor differences need not match.

The earlier transfer run used single-cache inference. This run batches the
write arms and replays the intact corrected cache separately. The frozen
and corrected arms match 31 of 32 earlier generated token sequences and
all 32 exact-correctness labels. Belgium's frozen completion changed
between two incorrect continuations, with a small first-token margin.
Two wider-write direct-question successes also had small first-token
margins of +0.0625, so the counts describe this particular execution.
The cohort and donor facts were reused. The experiment does not test an
answer-free write, broader retention, or runtime break-even.

The [CUDA receipt](../../visuaml-client/voxel-replay/evidence/local-qwen2b-write-coverage-cuda.json)
records all token scores and write sizes. Reproduce with the previous 2B
CUDA Torch and locked Transformers environment. Pass the local 2B checkpoint,
`evidence/local-s-attention-code-edit.json`,
`evidence/local-qwen2b-recall-transfer-cuda.json`, and an output path to
`tools/bench_qwen_recall_write_coverage.py --device cuda` from the replay directory.
