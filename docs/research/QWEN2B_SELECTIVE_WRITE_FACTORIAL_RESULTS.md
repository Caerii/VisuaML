# The smaller recurrent write is sensitive to the distractor

The [frozen runner](../../visuaml-client/voxel-replay/tools/bench_qwen2b_selective_write_factorial.py)
at `c48c330` separates the three factors changed together in the
[selection study](QWEN2B_SELECTIVE_MATRIX_WRITE_RESULTS.md). It crosses the
discovery and holdout facts with the original and insertion templates and
the two previously specified distractors. The resulting eight cells
contain 64 evaluated fact and prompt combinations. All passed token
alignment. The previously chosen early-plus-late 12-layer write stays
fixed throughout. Each cell measures it alongside the 18-layer write,
attention-only, and unedited. Each fact's prefill before the changed
suffix is shared across its four prompt contexts.

The primary measure requires both exact new-code answers and retention
of every individually correct old answer in the paired unedited cache.
The last column shows exact direct recall before applying the guard
criterion, to make the limiting read more visible.

| Facts | Template | Distractor | Attention-only joint | 12-layer joint | 18-layer joint | Direct question exact, 12 / 18 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Discovery | Original | Discovery | 0/8 | 3/8 | 4/8 | 6/8 / 7/8 |
| Discovery | Original | Holdout | 0/8 | 1/8 | 2/8 | 5/8 / 7/8 |
| Discovery | Insertion | Discovery | 0/8 | 3/8 | 4/8 | 5/8 / 7/8 |
| Discovery | Insertion | Holdout | 0/8 | 1/8 | 1/8 | 2/8 / 3/8 |
| Holdout | Original | Discovery | 0/8 | 4/8 | 4/8 | 6/8 / 7/8 |
| Holdout | Original | Holdout | 1/8 | 1/8 | 5/8 | 3/8 / 7/8 |
| Holdout | Insertion | Discovery | 1/8 | 5/8 | 7/8 | 7/8 / 8/8 |
| Holdout | Insertion | Holdout | 0/8 | 1/8 | 2/8 | 1/8 / 3/8 |

Changing only the distractor reduced 12-layer joint successes in all four
matched comparisons by 2, 2, 3, and 4 cases. The 18-layer write dropped in
three comparisons and gained one case on holdout facts under the original
template. Exchanging the fact cohort alone did not reduce the 12-layer
count. Inserting the sentence alone also did not reduce its count at fixed
facts and distractor. The smaller write never beat the full write on the
primary endpoint in this run. Its median direct-question margin relative
to the full write was lower in every cell, by 0.125 to 0.281 logits. These
results concern the two chosen distractors. The experiment does not
separate their wording, length, and effect on later context.

The factorial runner uses four cache rows. The earlier discovery and
holdout runs used ten rows, including candidate or padding rows.
Across the two overlapping cells, 251 of 256 exact per-probe labels
agreed. Three differed on discovery and two on the holdout. The
original discovery ranking of the two writes reversed under the new
batch geometry, so that original ranking was numerically fragile.
There is no new selection in this experiment. Every within-cell
policy comparison uses a single common batch.

The fact cohorts and prompt choices are reused and the cache edits rely
on answer-bearing donors. The experiment is a controlled comparison
within one checkpoint and two old-answer probes. The 64 combinations
are repeated measures over sixteen fact pairs, not 64 independent facts.

The [CUDA receipt](../../visuaml-client/voxel-replay/evidence/local-qwen2b-selective-write-factorial-cuda.json)
records per-cell and per-probe outcomes. In the same CUDA Torch and locked
Transformers environment run
`tools/bench_qwen2b_selective_write_factorial.py <2B checkpoint> evidence/local-qwen2b-selective-matrix-write-cuda.json <output> --device cuda`
from the replay directory.
