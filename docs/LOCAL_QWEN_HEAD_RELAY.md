# Separating attention routing from values in Qwen’s token relay

The token relay experiment found that the readout attention in Qwen block 22 carries much of the response to an edit at an earlier name. Here the experiment captures its individual attention heads and separates two possible causes. The earlier edit can change the probabilities assigned to tokens, and it can change the values that the tokens send. The experiment also tests whether three heads can reconstruct the whole relay. [Token relay study](LOCAL_QWEN_TOKEN_RELAYS.md)

## Probabilities and values

At the readout token, a head outputs a weighted sum of the values in the visible prefix. Denote its clean attention weights and values by `W` and `V`, and their changes under the earlier edit by `ΔW` and `ΔV`. The head difference is

`ΔW V + W ΔV + ΔW ΔV`.

The first term is the routing or key effect with values held fixed. The second is the value effect under the clean routing. The last term is their product. The code reconstructs the actual head activations with this identity and verifies the individual terms with independent live hooks that restore either the source key or the source value. [Lean identities](../visuaml-client/voxel-replay/proofs/AttentionHeadRelay.lean)

Only the source token’s key changes at this entry point. The readout query and all other keys keep their original input. Consequently the probabilities for the other positions change by a common factor, even though their relative odds stay fixed. The experiment checks this property across all tested heads and prompts. The term called routing can therefore include effects on positions whose keys were held fixed.

The common multiplier also lets us predict the edited head output from the original output and one source token's statistics. [Single-token attention replay](LOCAL_QWEN_ONE_TOKEN_ATTENTION.md)

## Measuring the behavior of a subset

The intervention substitutes the selected head activations at the input to the original attention output projection. Heads outside the subset keep their original clean activations. The experiments retain the block 23 readout-attention clamp from the earlier relay study, conditioned separately on the block 22 gate setting. This isolates the effects that pass through block 22 attention. Leaving all heads live reproduces the corresponding block 23 clamp experiment. Pasting all clean heads removes the earlier edit exactly. All component and subset predictions are read out after the actual remaining MLPs and normalization.

The head groups are chosen on 16 training prompts. One method takes the three largest projected residual changes. Two others minimize residual reconstruction error, either greedily or jointly over every three-head set. The score-based joint search instead uses a linearized estimate of the signed three-gate score response of each head. Its gradient is evaluated at the midpoint between the clean and fully edited residual. That approximation is used only to choose heads. All comparisons below use actual finite replay on 48 held-out prompts with fixed head sets.

## Local results

Across the held-out prompts, the head-space norms before the output projection were 2.38 for routing, 1.38 for the value term, and 0.091 for their product. The reconstructed change agreed with the actual head change to within 5.3e-6 relative error per batch. The largest error in the common rescaling of the other token probabilities was 1.01e-7. The first test batch also matched the independently restored key and value runs.

The table compares held-out score outcomes with the complete block 22 relay. The key-only and value-only conditions use all heads. The other selections use exactly three heads, with zero-based indices.

| Condition | Heads used | Three-gate RMS effect | Name-score error relative to full | Token-audit error relative to full |
| --- | --- | ---: | ---: | ---: |
| All | All | 0.002271 | 0% | 0% |
| Routing only | All | 0.001877 | 33.7% | 45.0% |
| Values only | All | 0.000734 | 83.9% | 67.7% |
| Largest magnitude, greedy residual, or joint residual | 0, 4, 8 | 0.004164 | 110.3% | 63.0% |
| Joint score | 0, 6, 13 | 0.002784 | **48.3%** | 72.5% |
| Seeded random | 6, 12, 9 | 0.001716 | 148.6% | 126.5% |

The routing-only and value-only score responses together left 1.94% of the full three-gate response unreconstructed in relative RMS. The score-based subset more closely reproduced the targeted name response than the equal-size residual and magnitude subsets. Its error on the separate token audit was larger. The choice of a small set of heads depends on which behavior it must preserve.

The full block 22 relay reproduced the previous isolated-relay scores bit for bit. The result concerns attention at one readout position and the tested earlier-name intervention. It identifies a source-conditioned routing effect and measures the limitations of compressing that effect to a few heads.

## Reproduce locally

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
python visuaml-client/voxel-replay/tools/evaluate_local_qwen_head_relay.py --reload
lean +leanprover/lean4:v4.35.0 visuaml-client/voxel-replay/proofs/AttentionHeadRelay.lean
```

[Raw routing, value, and head-subset results](../visuaml-client/voxel-replay/evidence/local-qwen-head-relay.json)
