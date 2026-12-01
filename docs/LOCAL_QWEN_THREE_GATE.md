# When three gate edits require a third-order prediction

The earlier Qwen experiment separated two effects of composing gate edits. An upstream edit changes the context in which a downstream edit acts, and the remaining decoder can respond nonlinearly to fixed edit vectors. This study adds a third gate edit in block 23 and asks whether measurements of the single edits and pairs still predict the joint response. [Two-edit study](LOCAL_QWEN_EDIT_COMPOSITION.md)

## Measuring the part that needs all three edits

The experiment edits 64 channels at the last token in each of blocks 21, 22, and 23. It reuses the first two channel sets and chooses the third by product activation magnitude times down-projection column norm on a separate training quartet. The 48 test prompts do not choose any channels. Opposing changes of `1+t` and `1−t` to the paths suppress each selected product by `t²`. The experiment runs all eight on/off combinations at two scales.

For a fixed upstream condition, let `E_C` be the change in the name score when the last gate is switched on. The third-order response is then `E_C(AB) − E_C(A) − E_C(B) + E_C(0)`. It is also the error in reconstructing the three-edit score from the seven lower-order combinations. It vanishes for a sum of arbitrary single- and pair-dependent functions. To separate the final readout’s effect, the experiment also repeats the four last-gate changes using its clean-path residual displacement, frozen across conditions. The third-order response of this control is the readout contribution. Subtracting it from the actual response gives the additional contribution that depends on recomputing the last gate edit. [Lean identities](../visuaml-client/voxel-replay/proofs/ThreeGateInteraction.lean)

## Predicting the missing local term

Let `x₀`, `x_A`, `x_B`, and `x_AB` be the observed inputs to the third MLP with the third edit off. Write `u = x_A − x₀`, `v = x_B − x₀`, and `w = x_AB − x_A − x_B + x₀`. For its selected gate products `p`, the leading correction to the mixed difference is `J_p w + H_p[u,v]`. The first term captures the upstream input change that already needs both edits. The second captures curvature within the third gate even when the two inputs add linearly. The predictor uses the clean-path Jacobian and mixed Hessian on just the 64 selected products, then projects their effects to the residual. The derivative uses the explicit SiLU formula because the installed fused kernel lacks nested forward differentiation. The actual model and the live validation still use the original kernel.

The score-only baseline extrapolates the four conditional score effects by setting their third difference to zero. A second baseline composes the residual edits from the single contexts and runs the actual final normalization and readout. The two derivative terms are evaluated separately and together. These predictors have access to the upstream-conditioned hidden state with the last edit off. They do not use the held-out three-edit score. The score audit covers the name pair and 16 additional token scores centered per prompt.

## Local results

The table compares score-prediction error with the pairwise score baseline, set to 100%. The comparison uses the same 48 held-out prompts for both scales.

| Predictor | Scale 0.25 | Scale 0.50 |
| --- | ---: | ---: |
| Pairwise scores | 100% | 100% |
| Pairwise residual edits through the actual readout | 228% | 242% |
| Add the local Jacobian term | 47.7% | 44.5% |
| Add the local Hessian term | 202% | 220% |
| Add both local terms | **4.6%** | **8.8%** |

The actual third-order name-score response was 2.72e-5 logits RMS at scale 0.25 and 0.00198 at scale 0.50. That is a 72.7-fold increase. A leading term proportional to the product of three quadratic suppressions would increase by 64 times when all three scales double.

At the larger scale, the frozen-edit readout contribution and the recomputed-gate contribution had RMS magnitudes of 0.00131 and 0.00275 logits. Both matter because their signed effects partly cancel. Keeping the actual nonlinear readout while ignoring the gate’s changing edit can therefore make prediction worse. Including both derivative terms recovered the local third-order residual vector to 6.3% relative RMS error at that scale. The 16 separate audit tokens showed a similar improvement. Their error went from 0.00128 logits RMS with pairwise score prediction to 0.0000710 with both local terms.

The larger joint edit matched live hooks bit for bit on all 48 prompts. The result covers these three late blocks, their fixed channel sets, and these inputs in one pretrained checkpoint. It shows that the leading missing response can be predicted from local derivatives even when a global pairwise score model leaves it out.

## Reproduce locally

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
python visuaml-client/voxel-replay/tools/evaluate_local_qwen_three_gate.py --reload
lean +leanprover/lean4:v4.35.0 visuaml-client/voxel-replay/proofs/ThreeGateInteraction.lean
```

[Raw effects and predictions](../visuaml-client/voxel-replay/evidence/local-qwen-three-gate.json)

[The centered-derivative study](LOCAL_QWEN_GATE_QUADRATURE.md) extends the same test to larger edits and compares derivatives at the clean point with derivatives along the actual finite displacement.
