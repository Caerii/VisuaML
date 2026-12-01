# Predicting how one token changes an attention head

The [head relay study](LOCAL_QWEN_HEAD_RELAY.md) found that editing an earlier name changes how the final token reads it. The same edit gives every other token's attention probability a common multiplier. Their proportions relative to one another stay the same. That lets us summarize the rest of the visible prefix as one weighted average per head and predict the edited attention result from that summary.

## What the head needs to remember

Imagine a head that gives the source name 10% of its attention. The remaining 90% goes to a fixed mixture of the other tokens. If the source name's share becomes 20%, the head now combines the name's new value with 80% of that same mixture. To find the new share, multiply the source's original odds by the exponential of its attention-logit change. Then convert those odds back to a probability.

The gate edit scales two factors by `1 + t` and `1 − t`. Their product is `1 − t²`. For the edited channels, the residual entering block 22 therefore follows `x − λd`, where `λ = t²` and `d` is their contribution through the down projection. The squared RMS normalization denominator is `mean(x²) + ε − 2λ mean(xd) + λ² mean(d²)`. After accounting for this denominator, the source value and its attention logit can be updated from precomputed projections. The readout query is fixed, and rotary position embeddings are evaluated at the original source and readout positions.

The exact-arithmetic identity applies to a fixed query and a fixed set of other visible keys and values. Preparing the replay reads the original head output and projects the edit direction once. Each new strength then uses the cached coefficients and one value vector per head, with no additional scan over the prefix. The experiment measures prediction error. It leaves wall-clock speed, cache construction cost, and full-model acceleration open.

## How it was tested

The reference is eager attention from the pinned local Qwen2.5-0.5B checkpoint. The four strengths are evaluated on the same 48 matched-name prompts, held out from the prior channel selection. Only the earlier-token edit in block 21 varies. The two later edits retain strength 0.75. Block 23's readout attention is held at its reference for each setting of the block 22 gate. This isolates the route through block 22 attention. The predicted and measured block 22 head outputs feed the same downstream computation.

The first-order control uses the derivative at the clean state in `λ`. Both methods use the same clean attention and the same edit direction. The downstream checks measure the score margin between the two candidate names, the conditional interaction of the later two edits, and centered scores for 16 unrelated tokens.

## Local results

| Earlier edit `t` | Selected gate product removed | Compact replay relative head error | Linear relative head error |
| ---: | ---: | ---: | ---: |
| 0.25 | 6.25% | 0.0142% | 0.585% |
| 0.50 | 25% | 0.00363% | 2.32% |
| 0.75 | 56.25% | 0.00164% | 5.11% |
| 0.90 | 81% | 0.00121% | 7.24% |

The head error is RMS error divided by the RMS measured head change from the clean state. The source probability error stayed below 1.24e-6 across prompts and heads. At the strongest edit the compact replay's downstream name-margin error was 1.99e-6 logits RMS. The error on the separate token audit was 4.72e-7 logits RMS, and the error in the conditional interaction score was 1.20e-6 logits RMS. At `t = 0.75`, the 48 reference name margins matched the earlier block 23 clamp receipt bit for bit. A separate float64 fixture also matched explicit dense softmax at six strengths.

The [spectral composition study](SPECTRAL_COMPOSITION.md) needed aligned input and output directions to predict what a residual stack would do. This attention result illustrates a different reusable interface. For the stated intervention, the source's odds and value trajectory plus the aggregate of all other values suffice. The pretrained check covers one Qwen checkpoint, one block transition, and a fixed readout query.

## Reproduce locally

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
python visuaml-client/voxel-replay/tools/evaluate_local_qwen_one_token_attention.py --reload
lean +leanprover/lean4:v4.35.0 visuaml-client/voxel-replay/proofs/SingleTokenAttentionLaw.lean
```

Lean checks the polynomial expansion and the mixture identity after clearing its denominator. The recorded model comparison measures the behavior of the floating-point implementation. [Measurements](../visuaml-client/voxel-replay/evidence/local-qwen-one-token-attention.json) · [Lean identities](../visuaml-client/voxel-replay/proofs/SingleTokenAttentionLaw.lean)

The [multi-token experiment](LOCAL_QWEN_ATTENTION_COMPOSITION.md) extends the replay to three earlier tokens and measures the error from simply adding their effects.
