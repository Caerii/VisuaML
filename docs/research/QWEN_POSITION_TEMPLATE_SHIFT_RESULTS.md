# Relative token offsets outperform field alignment after insertion

The [frozen runner](../../visuaml-client/voxel-replay/tools/bench_qwen_position_template_shift.py)
at `20cfd4b` inserts “The clerk paused.” between the notebook code and the
country declaration. The added sentence contributes five tokens inside the
original write window. Every original token is preserved on one side of the
insertion or the other. The write window grows from nine to fourteen token
rows. All eight training and eight evaluation token pairs passed alignment.

The experiment refits and verifies the original 2B spectrum from the
[shared-basis study](QWEN2B_SHARED_WRITE_BASIS_RESULTS.md). It then projects
the shifted test donors using two ways of placing those same four directions.
The token-offset method keeps the original nine coordinates relative to the
code and pads the end with zero rows. The field-aligned method inserts zero
rows at the new sentence and moves the following basis rows to their matching
original tokens. The shifted-template reference is fitted using the same
training facts with the sentence inserted. The per-fact reference computes
its own rank-four SVD from each shifted donor.

| Shifted-template write | Exact completion | Exact direct question | Both guards exact | All four exact | Median squared norm retained |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unedited | 0/8 | 0/8 | 8/8 | 0/8 | 0% |
| Full shifted window | 6/8 | 7/8 | 8/8 | 5/8 | 100% |
| Per-fact rank four | 6/8 | 6/8 | 8/8 | 4/8 | 96% |
| Field-aligned rank two | 4/8 | 4/8 | 8/8 | 1/8 | 79% |
| Field-aligned rank four | 5/8 | 6/8 | 8/8 | 3/8 | 90% |
| Token-offset rank four | 6/8 | 6/8 | 8/8 | 4/8 | 96% |
| Shifted-template rank four | 5/8 | 6/8 | 8/8 | 3/8 | 96% |
| Random rank four | 0/8 | 0/8 | 8/8 | 0/8 | 43% |
| Rebuild from corrected text | 6/8 | 7/8 | 7/8 | 4/8 | — |

The overlap with the shifted-template basis further discriminates the two
placements. The principal-angle cosines were approximately 1.000, 1.000,
0.997, and 0.166 under field alignment, versus 1.000, 1.000, 1.000, and 0.989
under token-offset alignment. Both preserve the first three dimensions
closely. Keeping the original offsets preserves the fourth, while moving
its rows with the original fields does not. The shifted cache difference
therefore has structure aligned to offsets from the edited code under
this insertion. The result is consistent with a transient trace propagated
into nearby tokens. It does not isolate the cause of that pattern or show
that the absolute sequence position is relevant. Here “token offset” always
means position relative to the start of the code window.

The evaluation facts are held out from both fits and reused from the original
template evaluation. This is one fixed five-token insertion, one checkpoint,
and one family of tasks. Field alignment holds the inserted tokens unchanged,
whereas offset alignment can write to them. Their difference can therefore
arise from information carried by the newly inserted tokens. All methods
use target donor differences, and no compression runtime was measured.

The [CUDA receipt](../../visuaml-client/voxel-replay/evidence/local-qwen-position-template-shift-cuda.json)
records the alignment geometry, overlap, reconstruction, and all probes.
Use the same CUDA Torch and locked Transformers environment. Pass the local
2B checkpoint, `evidence/local-qwen2b-shared-write-basis-cuda.json`, and an
output path to `tools/bench_qwen_position_template_shift.py --device cuda`
from the replay directory.
