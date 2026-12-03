# Shared position directions preserve fresh cache writes

The [frozen runner](../../visuaml-client/voxel-replay/tools/bench_qwen2b_shared_write_basis.py)
at `16247a2` fitted two bases on the eight
[rank-study facts](QWEN2B_RANK_WRITES_RESULTS.md). Each example is a nine-row
matrix of donor minus old cache values. Horizontal concatenation estimates
directions shared across token positions. Vertical concatenation estimates
directions shared across the 6,144 cache features. Both bases were fixed
before prefilling the eight new evaluation facts with a different distractor.
Every test case passed alignment. Its own donor difference supplied the
coefficients by orthogonal projection. No test readout selected a direction.

| Write | Exact completion | Exact direct question | Both guards exact | All four exact | Median squared norm retained |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unedited | 0/8 | 0/8 | 6/8 | 0/8 | 0% |
| Full nine-token donor write | 6/8 | 7/8 | 5/8 | 4/8 | 100% |
| Per-fact rank two | 2/8 | 7/8 | 5/8 | 1/8 | 81% |
| Shared position rank two | 1/8 | 7/8 | 5/8 | 0/8 | 81% |
| Shared position rank four | 6/8 | 7/8 | 6/8 | 4/8 | 97% |
| Shared feature rank two | 0/8 | 0/8 | 6/8 | 0/8 | 21% |
| Shared feature rank four | 0/8 | 0/8 | 6/8 | 0/8 | 31% |
| Random position rank two | 0/8 | 0/8 | 7/8 | 0/8 | 17% |
| Rebuild from corrected text | 8/8 | 6/8 | 2/8 | 2/8 | — |

The four shared position directions reproduced every full-window exact
label for both new-code prompts, including the misses. They preserved all
14 initially exact individual guard readouts. The full-window write lost
one initially correct country answer, and the per-fact and shared-position
rank-two writes each lost one initially correct archive answer. Across the
two rank-two position methods, the set of seven successful direct answers
was identical. The shared rank-two basis missed one completion that the
per-fact rank-two write produced.

For a fixed position basis `U`, the write is the projection onto its
columns, expressed in code as `U @ (U.T @ delta)`. The per-fact
coefficients still contain feature coordinates that depend on the donor.
By contrast, projecting onto the fixed feature basis restricts which
feature directions can carry each test fact. The tested feature bases
retained much less of the donor difference. These results support
transfer of position structure in this template and checkpoint. They do
not show that feature directions fail at larger ranks or after aligning
representations, or that the same position basis transfers to different
templates or models. Position rank four used four directions, while the
per-fact comparison used two. The direct matched-rank transfer comparison
is between the two rank-two position methods.

Collecting the eight training pairs and fitting the bases took 9.60 seconds
in this local run. All writes were materialized as dense native caches at
readout, and the benchmark does not establish compute or storage break-even.
The two old-answer guards sample limited retention. Exact scoring requires
the immediate expected token sequences.

The [CUDA receipt](../../visuaml-client/voxel-replay/evidence/local-qwen2b-shared-write-basis-cuda.json)
records outputs, norms, reconstruction errors, and training singular values.
Use the same CUDA Torch and locked Transformers environment. Pass the local
2B checkpoint, `evidence/local-qwen2b-rank-writes-cuda.json`, and an output
path to `tools/bench_qwen2b_shared_write_basis.py --device cuda` from replay.
