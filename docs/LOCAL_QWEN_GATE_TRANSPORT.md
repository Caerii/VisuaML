# What two cancelling gate edits do inside Qwen

The prior synthetic studies used two factors whose product could stay fixed or change under a controlled intervention. This study tests the same identities inside the loaded Qwen2.5-0.5B checkpoint. It edits activations at the last input token in decoder blocks 17 and 21, then watches how the original remaining layers transform the result. Block numbers are zero-based. The model weights are frozen. [Synthetic gate study](MULTIPLICATIVE_GATE_LEARNING.md)

## What changes at the gate

Qwen's feed-forward block multiplies its activated gate output `a = SiLU(gate_proj(x))` by its separate linear output `b = up_proj(x)`, channel by channel, before the down projection. The intervention acts on those two outputs after the activation. Replacing the values by `a(1+t)` and `b(1−t)` makes their product `ab(1−t²)`. The two terms linear in `t` cancel. Swapping the scales has the same effect. Giving the paths reciprocal scales leaves the product unchanged in exact arithmetic. Lean checks the corresponding polynomial identities. [Lean proof](../visuaml-client/voxel-replay/proofs/TransformerGateTransport.lean)

We also run each half of the opposing intervention separately. The two paths then make equal and opposite first-order residual changes. Subtracting the individual responses from the combined response isolates the multiplicative interaction at the block. Later layers are nonlinear, so the same subtraction in the final logits can include downstream curvature.

## What the model does with the change

Each method chooses 64 channels in each block. The score-selected method averages, over a separate set of training prompts, the linearized effect of suppressing each channel on the correct-versus-alternative name margin. The magnitude baseline selects channels with the largest mean activation times down-projection column norm. The random baseline uses a fixed seed. Selection never uses held-out name scores.

The test uses 48 fresh prompts per block and opposing scales with `t` equal to 0.125, 0.25, or 0.5. The ordinary comparison matches channel count and scale. A second comparison applies the same per-prompt norm budget to all three methods. It chooses the smallest projected norm available across them at `t = 0.5` and scales the other methods down to match. Both comparisons measure the name margin. The first also audits a fixed list of 16 other token scores, after subtracting their common shift.

The cached replay uses the original block order and arguments, changes only the last-token residual after the selected MLP, and checks the original output bit for bit. The full-model replay installs live hooks on the gate activation and the up projection and checks the selected edit at `t = 0.5` on every test prompt. The linear prediction for each test prompt uses the exact derivative of the frozen downstream score at the clean state. It audits transport accuracy rather than choosing the held-out edit.

## Local results

At `t = 0.5`, each channel in the selected set loses one quarter of its product. The table reports the resulting signed change in the name margin. Positive means movement toward the alternative. The last column is the mean root-mean-square shift across the 16 audit tokens.

| Block | 64-channel method | Mean signed margin change | Mean absolute margin change | Audit RMS |
| --- | --- | ---: | ---: | ---: |
| 17 | Score-selected | +0.249 | 0.249 | 0.050 |
| 17 | Magnitude | +0.048 | 0.094 | 0.070 |
| 17 | Random | −0.014 | 0.015 | 0.010 |
| 21 | Score-selected | +0.136 | 0.158 | 0.072 |
| 21 | Magnitude | −0.135 | 0.181 | 0.119 |
| 21 | Random | +0.002 | 0.012 | 0.010 |

No intervention changed which name won on the 48 held-out prompts. The magnitude baseline in block 21 moved the scores more in absolute terms and reinforced the original preference on average. Its larger effect also reached the other token scores more strongly.

For the score-selected channels, doubling `t` approximately quadrupled the mean absolute score effect. The sequence was 0.0158, 0.0629, and 0.2492 in block 17 and 0.0102, 0.0406, and 0.1577 in block 21. At the largest scale, the mean absolute error of the clean-state linear prediction was 0.0060 and 0.0096 logits, respectively.

All 96 selected interventions matched the corresponding full-model hook scores bit for bit. Swapping the two scales or applying reciprocal scales moved the scores by at most 6e-6 logits from their respective controls. The local mixed-difference relative error was below 6e-6. At the name score, the mixed difference differed from the paired-only response by 19.3% and 47.2% in relative vector norm across the 48 prompts. Thus a precise interaction identity in the gate does not imply the same decomposition at the output.

Matching the actual residual norm still favored the score-selected channels for this task. The signed mean shifts were +0.057, +0.007, and −0.014 in block 17 for score-selected, magnitude, and random channels respectively. They were +0.026, −0.012, and +0.002 in block 21. The mean absolute residual norms were 0.180 and 0.325 in the two blocks, and the largest per-prompt relative mismatch was below 1.3e-5. The score-selected direction weakened the original preference for 48 of 48 prompts in block 17 and 39 of 48 in block 21.

These measurements apply to 64 post-activation channels at one token in two blocks of one frozen checkpoint. They show causal effects on a particular name preference and an audit set of token scores.

## Reproduce locally

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
python visuaml-client/voxel-replay/tools/evaluate_local_qwen_gate_transport.py --reload
lean +leanprover/lean4:v4.35.0 visuaml-client/voxel-replay/proofs/TransformerGateTransport.lean
```

[Raw channel selections, intervention scores, and full-model checks](../visuaml-client/voxel-replay/evidence/local-qwen-gate-transport.json)

[The curvature trace](LOCAL_QWEN_CURVATURE_TRANSPORT.md) follows the interaction discrepancy through the downstream model and checks the largest source with finite replay.
