# Composing two gate edits in pretrained Qwen

A gate edit can change what a second gate receives. Separately, the remaining decoder can respond nonlinearly even when both edits add fixed residual vectors. This experiment distinguishes those two effects in the locally cached Qwen2.5-0.5B checkpoint. It also tests a small correction that uses a derivative of the selected gate channels. [Cross-model gate study](LOCAL_GATED_MODEL_TRANSFER.md)

## What each run measures

The edits suppress 64 channels in block 21 and another 64 in block 22, at the last token of each input. Both sets were selected on earlier training prompts and frozen before this study. Opposing factors of `1+t` and `1−t` make the selected gate products `1−t²` times their original values. The same scale is used at both blocks.

The normal joint run recomputes the block 22 edit after the block 21 change. A counterfactual run instead takes the residual displacement caused by the block 22 edit on the clean path and adds that same vector after block 22 on the edited path. Both then use the original remaining layers. Their difference measures the effect of recomputing the gate edit in its changed context. Comparing the counterfactual score to the sum of the single-edit effects measures the downstream interaction between the fixed displacements. These contributions add exactly to the joint-minus-additive score difference. [Lean proof](../visuaml-client/voxel-replay/proofs/GateEditComposition.lean)

The predictor uses the block 22 pre-MLP input observed on each of the single-edit paths. At the clean input, it differentiates only the 64 selected gate products along the actual change in that input. Multiplying the derivative by the corresponding down-projection weights and suppression strength estimates how the second edit should change in the new context. The prediction uses the actual upstream-only path and requires no observed scores from the joint run. A gain-only control keeps just the part of the predicted change parallel to the clean second edit.

To test a correction, subtract the predicted change from the actual joint activation and replay the original suffix. The target is the frozen-second-edit counterfactual. The correction leaves the nonlinear response of the remaining model to fixed displacements in place. The 16 additional audit scores are centered per prompt to remove their common shift.

## Local results

Each row summarizes 48 held-out prompts. All score entries are RMS logit differences. The predictor error is its remaining discrepancy from the actual joint run, divided by the error of simple additivity.

| Opposing scale | Joint change | Joint-minus-additive | Recomputed gate contribution | Remaining decoder contribution | Local derivative predictor error |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.25 | 0.08743 | 0.001538 | 0.002212 | 0.000795 | 3.5% |
| 0.50 | 0.37420 | 0.028284 | 0.039938 | 0.013559 | 12.9% |

The gate contribution can be larger than the total interaction because the decoder term partly cancels it. A frozen second edit alone was therefore worse than the additive score baseline here. The gain-only control left 72–74% of the additive error, while the full directional prediction left 3.5–12.9%. Doubling both opposing scales increased the measured interaction by 18.4 times. A bilinear leading term in the two residual suppressions would increase by 16 times.

The local derivative predicted the actual change in the second edit vector to 1.7% and 6.7% RMS relative error at the smaller and larger scales. Subtracting that prediction removed 97.6% and 90.9% of the recomputed-gate score effect in RMS. The remaining total discrepancy from additivity was 48.9% and 37.8% of the original interaction, which includes the downstream nonlinearity the correction targets only indirectly.

Across the 16 separate audit tokens, the larger edit’s recomputed-gate effect was 0.01074 logits RMS before compensation and 0.000768 after it, a reduction of 92.9%. The smaller edit went from 0.000647 to 0.0000117. These are discrepancies from the frozen-edit counterfactual with common shifts removed. The audit tokens did not participate in choosing the channels or computing the correction.

These measurements concern activation edits on a frozen checkpoint, with both gates intervened on at a single token. The 48 larger joint edits matched direct full-model hooks bit for bit.

## Reproduce locally

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
python visuaml-client/voxel-replay/tools/evaluate_local_qwen_edit_composition.py --reload
lean +leanprover/lean4:v4.35.0 visuaml-client/voxel-replay/proofs/GateEditComposition.lean
```

[Raw joint, frozen, predicted, and compensated scores](../visuaml-client/voxel-replay/evidence/local-qwen-edit-composition.json)

[The three-gate experiment](LOCAL_QWEN_THREE_GATE.md) tests where pairwise extrapolation breaks and uses both a local Jacobian and a mixed Hessian to predict the missing response.
