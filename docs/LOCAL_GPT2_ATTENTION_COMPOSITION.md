# Shared attention normalization in GPT-2 and Qwen

When several token edits compete for a fixed attention query, the changes combine through a shared softmax denominator. The [Qwen experiment](LOCAL_QWEN_ATTENTION_COMPOSITION.md) derived the rule and tested it at one layer. Here the same calculation is applied to pretrained GPT-2 at blocks 7 and 11, with block numbers counted from zero.

## What GPT-2 changes

The underlying mixture calculation is the same in both models. The part that translates a residual edit into a new key and value depends on the architecture. GPT-2 centers its input in LayerNorm. For an affine edit `x − λd`, center both `x` and `d` across the hidden features. The squared normalization denominator is then the same quadratic evaluated on those centered vectors. GPT-2 also learns an offset in LayerNorm. Its projection into the key and value spaces must be added to the corresponding projection biases. These offsets stay fixed as the denominator changes.

GPT-2 uses one packed query/key/value projection and no rotary embedding in this attention block. The local comparison measures native eager attention and uses its recorded clean query. That leaves the shared normalization code independent of how the queries and keys were built.

## Intervention

At each earlier name occurrence, the experiment scales 64 post-activation units in the preceding MLP by `1 − t²`. The units are chosen once per layer from the largest outgoing projection-row norms, without using the prompt outcomes. Each edited residual changes along the selected units' original contribution to the layer output. The predictor compiles that direction from the clean run. The reference applies the intervention with hooks inside GPT-2's actual forward computation.

The 48 held-out prompts and ten strength combinations follow the Qwen study. All eight on/off combinations support pair and triple interaction measurements. The two additional combinations use unequal strengths. For the all-on and unequal-strength trials, the experiment replaces just the final readout's attention heads with the compact prediction or the sum of isolated effects. It then runs the actual remaining network and reads the margin between the two candidate next names. This downstream comparison uses the original prompt's last token. The appended punctuation is a future position and is outside the fixed query's attention mask.

## Results

| GPT-2 attention block | Measured triple interaction RMS | Compact error relative to triple interaction | Name-margin error, adding isolated effects | Name-margin error, compact replay |
| ---: | ---: | ---: | ---: | ---: |
| 7 | 0.00003743 | 3.43% | 0.000550 logits | 0.00000176 logits |
| 11 | 0.00009085 | 3.56% | 0.001164 logits | 0.00000115 logits |

Name-margin errors are RMS for the all-on trial. The compact replay also improved the margin on both unequal-strength trials at each depth. Across all trials, the largest absolute error in a source attention probability was 1.33e-6. The pair contrasts had at most 0.134% relative error. The triple contrast is smaller and subtracts eight measurements, so a similar absolute error is a larger fraction of the signal.

The shared mixture explains the measured attention interactions in these two GPT-2 blocks and in the prior Qwen block. The interventions differ in how they obtain the affine residual direction. The GPT-2 downstream replay also retains all native later attention paths. These differences make the relative magnitudes unsuitable for comparing the models' intrinsic interaction strength.

## Reproduce locally

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
python visuaml-client/voxel-replay/tools/evaluate_local_gpt2_attention_composition.py --reload
lean +leanprover/lean4:v4.35.0 visuaml-client/voxel-replay/proofs/AttentionEditCompetition.lean
```

[GPT-2 receipt](../visuaml-client/voxel-replay/evidence/local-gpt2-attention-composition.json) · [Qwen receipt](../visuaml-client/voxel-replay/evidence/local-qwen-attention-composition.json)

The [moving-query experiment](LOCAL_GPT2_QUERY_MOMENTS.md) asks what to keep when the query also changes which keys it favors.
