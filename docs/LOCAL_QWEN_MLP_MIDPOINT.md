# What creates the nonlinear response inside Qwen’s block 22

The previous trace found that Qwen2.5-0.5B’s block 22 feed-forward network was the largest downstream source of the name-score response to opposing gate edits at block 21. This experiment opens that feed-forward block and asks which operation creates the extra response. It uses the same frozen checkpoint, channel selection, and 48 held-out prompts. [Downstream trace](LOCAL_QWEN_CURVATURE_TRANSPORT.md)

## Three contributions to one product

Let `x₊` and `x₋` be the activations just after block 22 attention in the two edited runs. Their mean is `x̄`. Run the MLP on `x̄`, then compare its output with the mean output from running the MLP separately on `x₊` and `x₋`. The skip connection is linear, so the difference at this cut comes from the feed-forward branch. The score effect comes from replaying the unchanged remaining model.

The MLP first applies RMS normalization, then multiplies the activated gate path `a` by a linear path `b`. That gives three terms.

- **Input normalization.** Normalizing the mean input can differ from averaging the two normalized inputs. Evaluate the product at each and subtract.
- **Gate activation.** On the mean normalized input, the linear path is the mean of its two responses. The SiLU gate can differ from its own mean response. Multiply that difference by the linear path.
- **Path co-movement.** The mean of two products equals the product of the means plus the product of the signed half-differences. This last term measures whether the two paths move together along the opposed edits.

The code retains a small floating-point remainder from the nominally linear path and checks that the sum, after the down projection, reconstructs the actual MLP residual. Lean checks the cleared-denominator identities. [Lean proof](../visuaml-client/voxel-replay/proofs/GatedMidpoint.lean)

## Removing a contribution in the actual model

The clean score derivative estimates the name-score effect of each term. We also subtract each term directly from the midpoint residual after block 22 and run the original model from that state. Removing the complete realized residual must recover the score obtained when replay starts before the MLP instead. This independently checks the intervention at the stage boundary.

The training prompts determine which component to examine at the channel level. Within that component the score-based method chooses 64 channels whose projected effect aligns with the complete component’s score effect. The magnitude method chooses 64 channels by mean absolute contribution times down-projection weight norm. The random method uses a fixed seed. All three are tested on fresh prompts both at their native sizes and at the smallest projected residual norm across methods for each prompt, with a check on actual realized norms.

A separate comparison fits a single scale between zero and one on training prompts to approximate the full term with each 64-channel subset. It applies that scale unchanged on the held-out prompts.

## Local results

The path co-movement term was the largest on training and held-out prompts. Its derivative-based RMS effect on the name score was **0.0345 logits**, compared with **0.0115** for SiLU activation and **0.00523** for input normalization. Removing the path co-movement term at the actual block midpoint left **24.9% of the original stage response in RMS**. Removing the entire realized residual reproduced the score from the previous cut bit for bit on all 48 prompts. The reconstructed block residual had a maximum relative error of 8.33e-5.

| Channel method | RMS effect of removal | RMS fraction of full co-movement response left |
| --- | ---: | ---: |
| Score-selected, 64 channels | 0.0440 | 36.8% |
| Magnitude, 64 channels | 0.0288 | 18.4% |
| Random, 64 channels | 0.000281 | 100.2% |
| All channels | 0.0340 | 0% |

The score-selected group had a larger effect than the complete term because the omitted channels partly cancel it. The magnitude control reproduced the full effect more closely at native scale. At equal residual norm, score-selected channels produced the strongest effect, although the common norm was small. The RMS fraction remaining was 97.0% for the score-selected group, 97.9% for magnitude, and 100.2% for random.

Removing the three terms separately through the original downstream layers gave RMS effects of 0.00509, 0.01151, and 0.03403 logits. Their summed score effect reconstructed the actual finite stage response to 0.22% relative RMS error. The largest mismatch in matched residual norms was 0.034%. The training calibration reduced the score-selected group to 48% of its native amplitude. It left 41.0% of the full term’s held-out response unreconstructed, versus 36.8% with the native edit. The magnitude and random controls were unchanged by the bounded calibration.

These are activation interventions on one MLP and one specific name-score response in a frozen pretrained model. They implicate an interaction between two paths and show how cancellation among channels changes its net effect.

## Reproduce locally

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
python visuaml-client/voxel-replay/tools/evaluate_local_qwen_mlp_midpoint.py --reload
lean +leanprover/lean4:v4.35.0 visuaml-client/voxel-replay/proofs/GatedMidpoint.lean
```

[Raw component scores and channel interventions](../visuaml-client/voxel-replay/evidence/local-qwen-mlp-midpoint.json)

[The cross-check on Gemma](LOCAL_GATED_MODEL_TRANSFER.md) tests the same gate mechanism in a checkpoint with GELU and an additional output normalization.
