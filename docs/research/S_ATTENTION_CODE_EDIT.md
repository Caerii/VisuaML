# Where Qwen reads a notebook code

The previous [cache experiment](R_FAST_WEIGHT_SYNTHESIS.md) found that attention key/value state was sufficient for code recall on a small Qwen3.5-0.8B Base cohort. This experiment asks where that information can be changed while preserving a separate old recall cue.

Each request contains an archive code, a notebook code, and a country. The original notebook starts with the archive value. The donor changes only the two notebook-code tokens. The archive and country stay in place. Both runs process the same distractor before VisuaML copies any cache entries. Each read then starts from its own copy of the edited cache.

## Discovery and checks

The model has six full-attention layers. Each has two cache heads shared across eight query heads. Layer and head numbers are zero-based. In four discovery cases, each layer and cache head is tested in two ways. Copying its entries into the original run measures what it can do on its own. Restoring its original entries in a fully transplanted cache measures what the larger edit loses without it. Both tests keep the weights frozen.

The footprint search orders the tested candidates by copied scalar count. It covers individual cache heads, the two notebook-token positions, keys and values separately or together, and selected multi-head combinations. The chosen footprint must update the notebook code and preserve the archive code and country in all eligible discovery cases. The later pruning pass checks single- and double-record deletions from the chosen footprint using the same discovery cases. A record is one key or value vector at one head and token position.

Evaluation uses eight held-out prompts with code words and a distractor absent from discovery. A case is eligible when both original and donor replays independently pass their expected reads. Germany and Brazil were excluded before the edit test because the intact donor failed the country read. The six eligible cases are the main denominator. The offsite control uses the same write footprint at distractor positions.

## Native results on the RTX 3080

Copying all entries for any single tested layer or head was insufficient on the four discovery cases. The combined edit used cache head 0 in layer 11, cache head 1 in layer 15, and cache head 0 in layer 19. Copying both keys and values at both code-token positions in those heads yielded the new notebook code and retained the original archive code in all six eligible held-out cases. The position-matched-size distractor control yielded zero updates. None of the 123 smaller candidates in the initial grid passed even the notebook screen on all four discovery cases.

The submask audit screened all 298 ways of retaining 9, 10, or 11 records from the 12-record write. Eleven masks passed all three discovery reads. None updated all six held-out codes, although all eleven preserved the six archive codes. In the audit's deterministic argmax replay the 12-record edit again passed all six notebook and archive reads. It preserved five of six country reads. Greece had an exact zero-logit tie between the correct country token and another token. The original run selected the correct token at that tie, and the deterministic replay selected the other token. The 12-record write copies 3,072 scalars in 6 KiB of bfloat16 storage. It is the smallest tested reliable notebook-plus-archive edit within these grids, with the separate country limitation.

Pruning produced a nine-record mask that passed all three reads on the four discovery cases. The last 45 one- or two-record deletions failed the notebook screen. The nine-record mask updated four of the six held-out notebook codes, while preserving all six archive codes and countries. The position-matched-size distractor control updated zero. With another distractor appended after the intervention, this mask recovered five new codes, six archive codes, and three countries. With that same extra text, the original unedited replay recalled four countries, and the intact donor recalled five new codes, five archive codes, and one country. The extra distractor changed the controls themselves.

Restoring individual query-head outputs at the final notebook cue in the nine-record edit reduced the new token's margin most at layer 19 query head 1 and layer 15 query head 7. The mean reductions across four discovery cases were 1.23 and 1.14 logits. Each restoration had an unmodified row in the same CUDA batch. The query-head result identifies readout contribution for this intervention. The shared cache-head writes show where the intervention acts on stored state.

The matching checkpoint revision is `dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68`. Run from `visuaml-client/voxel-replay` with the same local CUDA environment as the earlier Qwen experiments.

```powershell
python tools/qwen_attention_code_edit.py C:/checkpoints/qwen35-08b C:/runs/s-attention-code-edit.json
python tools/qwen_attention_code_edit.py C:/checkpoints/qwen35-08b C:/runs/s-attention-code-final.json --frozen-receipt C:/runs/s-attention-code-edit.json --prune-records --trace-readers --later-distractor
python tools/qwen_attention_code_edit.py C:/checkpoints/qwen35-08b C:/runs/s-attention-code-mask-audit.json --batch 16 --frozen-receipt C:/runs/s-attention-code-edit.json --audit-record-masks
```

The [verified receipt](../../visuaml-client/voxel-replay/evidence/local-s-attention-code-edit.json) records the individual outputs, controls, candidate masks, and hashes of the native receipts.
