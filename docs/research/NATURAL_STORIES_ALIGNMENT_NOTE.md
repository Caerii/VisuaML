# Reading-time alignment in the packaged Futrell benchmark

The pinned Brain-Score Language benchmark labels each stimulus with the correct Natural Stories display word. Many attached reading times match the corrected release at the following word. This note records the mismatch and isolates its effect on held-out regression using the same predictions and reader/item intersection.

## Inputs and exact joins

We used Brain-Score Language `cc9f623151b5e64be1919c8a8a8b08edc317b784`, Brain-Score Core `bad94d8c69b41df53391d93045a19a1046722ceb`, the Futrell assembly with SHA-1 `381ccc8038fbdb31235b5f3e1d350f359b5e287f`, and the corrected Natural Stories release at `4700daad696e942f5aba23c957a7423d0de66612`. Match display words on `(story_id, word_id)` to `(item, zone)`. Match trials on those coordinates and `subject_id = WorkerId`, with exactly equal `RT` for the offset audit. Retain the unique stimulus ID and do all shifts within story. Keep the original package unchanged. [Brain-Score plugin](https://github.com/brain-score/language/blob/cc9f623151b5e64be1919c8a8a8b08edc317b784/brainscore_language/benchmarks/futrell2018/benchmark.py) · [Corrected release](https://github.com/languageMIT/naturalstories/tree/4700daad696e942f5aba23c957a7423d0de66612)

All 10,256 display words agree. The package has 848,768 nonmissing RT entries. Of these, 110,496 match the corrected trial at the same position and 778,521 match under package position plus one. Counts can overlap when adjacent stored RTs happen to be equal. Story 3 includes a raw blank and a change in offset. Reconstructing the 848,875 corrected release trials from the two raw batches requires subtracting one from ordinary raw zones, dropping Story 3 raw zone 231 and subtracting two after that blank in Story 3. Parsed corrected sentence starts number 485. The package labels 481 starts, 475 of which are shared with the parsed corrected positions.

## Effect on model comparisons

The official packaged DistilGPT-2 result from the public API is 0.35291977 raw Pearson, 0.85804302 ceiling and 0.41130777 normalized. Preserve these numbers in any comparison. Matching only positions eligible in three RT alignments, we also score identical clean model predictors on the published corrected alignment, the unmodified package and a corrected-next-word sensitivity. These are leave-one-story-out log-millisecond regressions, not official scores.

The original pilot contributes 640 words, 52,467 common trials and 176 readers. Mean gains below are equal-story reductions in held-out MSE versus lexical controls.

| Checkpoint | Alignment | Current | Lag | Both |
| --- | --- | ---: | ---: | ---: |
| Qwen | Corrected | −0.0000193 | 0.0000707 | 0.0000496 |
| Qwen | Packaged | 0.0001015 | 0.0000555 | 0.0001467 |
| Qwen | Corrected next word | 0.0001234 | 0.0000463 | 0.0001598 |
| GPT-2 | Corrected | 0.0000018 | 0.0000849 | 0.0000811 |
| GPT-2 | Packaged | 0.0001572 | 0.0000815 | 0.0002246 |
| GPT-2 | Corrected next word | 0.0001855 | 0.0000733 | 0.0002449 |

The package-minus-corrected difference for the current-word gain is +0.0001207 on Qwen (95% story interval −0.0000141 to +0.0002556) and +0.0001554 on GPT-2 (−0.0000225 to +0.0003333). Both estimates are imprecise, but the direction of the change is similar to assigning the following word's RT explicitly. The results do not adjudicate every benchmark setting and do not establish which regression terms caused the original aggregate compatibility score.

## Minimal reproduction

Run from `visuaml-client/voxel-replay`, using the existing [locked Natural Stories environments](../NATURAL_STORIES_RESULTS.md). `DATA/run` denotes a completed pilot prediction directory.

```powershell
python -m natural_stories.audit_packaged DATA/naturalstories DATA/futrell-packaged.nc DATA/offset-check.json
python -m natural_stories.alignment_impact DATA/naturalstories DATA/futrell-packaged.nc DATA/run DATA/impact.json
# Run in the Brain-Score environment with the checksum-verified assembly in BRAINIO_HOME.
python -m natural_stories.smoke DATA/official-rescore.json --alignment-corpus DATA/naturalstories
```

The first command requires no model weights. The second and third preserve the stimulus and participant key intersection, permitting an independent check of the performance effect. The note and aggregate receipts are suitable for private review. Raw human observations and licensed text remain in external storage. [Pilot regression receipt](../../visuaml-client/voxel-replay/evidence/local-h1-alignment-impact.json)
