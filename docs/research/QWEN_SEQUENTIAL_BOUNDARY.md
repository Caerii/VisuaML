# Sequential edits leave a trace outside the write locations

The [boundary-band study](QWEN_BOUNDARY_BANDS.md) measured a single update
after a distractor. This experiment carries the edited cache through a
second distractor, then asks whether the same edit can change the notebook
again while preserving a distinct archive answer. It also tests whether
undoing the write restores the state of a conversation that never received
the edit.

## Method

Freeze eight new records with three two-token notebook values and a
separate two-token archive value. Qualify each record using unedited
transcripts before running the intervention. Report both canonical recall
and recall that also survives alternate wordings. Advance live caches
only with the distractor. Query copies so a readout cannot rewrite the
history used by a later edit.

Apply the first change from A to B to the notebook's attention window,
with or without the late recurrent band selected on earlier 0.8B data.
Compare two strengths, 62.5% and 87.5% of the reference attention
displacement. After a second distractor, compare additive edits to C,
refreshing the late band from clean C, and starting from advanced but
unedited A. In the endpoint control, put the exact final attention window
and late recurrent matrices of the sequential edit into advanced A.
For rollback, apply an inverse write or restore both edited locations
exactly from advanced A. The runner checks both endpoint controls for
exact equality at the copied locations and measures residual differences
in the rest of the cache.

For the input-processing comparison, replay the same second distractor
in one warm chunk or one token at a time over four actual edited histories.
Time cache joining and splitting in both arms. The later readouts are
performed with the same token-by-token reader for both arms.

## Results on the RTX 3080

Three of eight frozen records qualified on 0.8B with both wordings.
On 2B, one of eight qualified with the canonical wording and zero
qualified on both. These denominators limit conclusions about 2B
and cross-model transfer.

| Checkpoint | Attention strength | Second edit, attention alone | Second edit, with late band | Exact reset, old and archive recall |
| --- | ---: | ---: | ---: | ---: |
| 0.8B, both wordings | 62.5% | 0/3 | 1/3 | 3/3 |
| 0.8B, both wordings | 87.5% | 3/3 | 3/3 | 3/3 |
| 2B, canonical | 62.5% | 0/1 | 0/1 | 1/1 |
| 2B, canonical | 87.5% | 0/1 | 1/1 | 1/1 |

The endpoint-only control, late-band refresh and direct combined edit
had the same complete-pass counts as the combined sequential edit on
every row. The extra history therefore made no difference to this
pass count. The state itself changed. At 87.5%, copying back the clean
attention window and late recurrent matrices still left a raw L2
difference of 3.59–4.55 in other attention positions, 0.21–0.25 in the
other recurrent matrices, and 6.84–8.52 in the convolution states.
Those are raw norms in different spaces. Their magnitudes cannot be
compared as measures of causal importance. The same downstream
differences distinguished each sequential route from its matched
endpoint control. An inverse write also left residuals at the edited
locations. Undoing the visible answer can therefore preserve a history
of the write in other state. A serving cache should retain the exact
version and branch for a rollback requiring the original state.

Warm interlude replay matched every two-token readout of the combined
sequential arm across both strengths and all four probed wordings,
including the unqualified alternate readouts on the single 2B record.
On 0.8B the sum of the three measured interludes fell from 7.70 s to
0.89 s (8.65×). On 2B the one interlude fell from 2.83 s to 0.41 s
(6.88×). These times cover input replay and cache handling. They do
not cover proposing the edit, or generating and checking the answers.

## Reproduction

Use the pinned CUDA Torch and Transformers 5.5.4 dependencies in the
[warm replay report](QWEN_WARM_CHUNK.md). The runner takes the local
checkpoint path, the previous 0.8B boundary-band receipt, and an output
path. The design was frozen at `88643cf`.

[Runner](../../visuaml-client/voxel-replay/tools/bench_qwen35_sequential_boundary.py) ·
[0.8B receipt](../../visuaml-client/voxel-replay/evidence/local-qwen3.5-0.8b-base-sequential-boundary-cuda.json) ·
[2B receipt](../../visuaml-client/voxel-replay/evidence/local-qwen3.5-2b-base-sequential-boundary-cuda.json)
