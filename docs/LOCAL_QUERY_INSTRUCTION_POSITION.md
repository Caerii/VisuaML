# Controlling absolute position in instruction readouts

The [depth trace](LOCAL_QUERY_INSTRUCTION_DEPTH.md) found a perfect GPT-2 probe at the embedding layer, before the model could read the instruction. Every instruction used the same delimiter token, but it appeared at different absolute positions. This experiment explicitly controls the position supplied to the model.

## What changes in the forward pass

For each prompt, add the same offset to all its position IDs so the chosen readout lands at position 48. Apply this in separate passes for the instruction delimiter and the fragment end. The token sequence, attention mask, and distance between tokens stay fixed. The training and test prompts receive the same control. Unrelated reference prompts used to center the features are also aligned.

For GPT-2, the experiment changes the learned absolute position embeddings of the input tokens. The aligned readout's token embedding and position embedding now match across both prompts in a pair. Any subsequent difference can depend on the visible context. This control changes the whole absolute frame, so a change at a later block cannot be attributed only to subtracting a positional feature at the readout.

For Qwen's rotary attention, a common position shift adds the same rotation to queries and keys. Their dot products are preserved in exact arithmetic because this rotation preserves inner products and the relative positions stay fixed. The local runner also measures activation changes on one fixed set of name pairs after shifting the positions, including floating-point differences. Lean checks the dot product identity for a rotary pair.

## Readout experiment

The runner uses the same train/test prefixes, held-out task families, and five sampled blocks per model as the earlier study. It fits a separate probe for each position, block, and held-out family, then compares the fixed-threshold pair result with threshold-free ordering. The native-position reference comes from the preceding recorded run. The aligned run checks that neither model can distinguish a pair at the embedding layer from the aligned readout alone.

## Results

| Model and readout | Block | Native correct pairs | Aligned correct pairs | Native ordered pairs | Aligned ordered pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| GPT-2, instruction end | 0 | 36 | 0 | 36 | 0 |
| GPT-2, instruction end | 11 | 0 | 0 | 18 | 36 |
| GPT-2, fragment end | 11 | 0 | 5 | 22 | 28 |
| Qwen, instruction end | 6 | 36 | 36 | 36 | 36 |
| Qwen, fragment end | 23 | 5 | 5 | 36 | 36 |

All 36 aligned pairs tied at the embedding layer in both models. GPT-2's apparent perfect embedding result therefore depended on the original positions. At later depths its readouts also changed with the absolute frame. For example, the last instruction-end probe ranked all aligned pairs correctly but still got none of them right at its fixed threshold. Its across-family mean AUC was 0.75 in that condition.

Qwen's aggregate decision and ordering counts stayed the same at all five blocks and both readouts. On the fixed name fixture, the largest activation difference from shifting positions was 0.000269 in L2 norm. Its last fragment-end probe still ordered all 36 held-out pairs correctly and classified only five. Absolute position does not explain that threshold failure on this set. This control preserves relative spacing, including instruction lengths, so it does not rule out relative-position or wording shortcuts.

## Reproduce locally

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
python visuaml-client/voxel-replay/tools/evaluate_local_query_instruction_position.py --reload
lean +leanprover/lean4:v4.35.0 visuaml-client/voxel-replay/proofs/SingleTokenAttentionLaw.lean
```

[Aligned and native readout evidence](../visuaml-client/voxel-replay/evidence/local-query-instruction-position.json)

The [activation interchange experiment](LOCAL_QUERY_INSTRUCTION_INTERCHANGE.md) swaps aligned activations to test which sites affect the later instruction readout.
