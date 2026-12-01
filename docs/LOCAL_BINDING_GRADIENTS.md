# How the same activation change affects different prompts

The [matched name-cue study](LOCAL_BINDING_INTERACTIONS.md) found a measurable effect in four directions learned from training prompts, with larger effects in the discarded remainder. This follow-up measures how the output responds to a change around each individual prompt. It tests whether that information can compress a donor edit while retaining its effect.

## Follow the model's score along the edit

The starting activation comes from the last prompt token at the previously selected block. The donor comes from a matched sentence with the opposite repeated name. Let `d` be the donor's activation minus the starting activation. The score is still the first candidate name's logit minus the second's. We compute gradients with respect to a change at that one token, while the whole prefix, other token positions, and weights stay fixed.

The gradient at the original activation gives the tangent prediction for the full donor edit. For a finite change, the exact change in score is the integral of the directional derivative along the straight path from the original activation to the donor activation. We approximate the integral with five gradient samples at equal spacing and the trapezoid rule. This differentiates the actual final layers and normalization. The straight-path identity also underlies integrated gradients. [Integrated gradients, Sundararajan et al.](https://proceedings.mlr.press/v70/sundararajan17a.html)

## Compare interventions at the same edit budget

All 48 held-out prompts per model use the same donor pairs and block choices as before. The new directions are prompt-specific. The intervention budget for each prompt is the norm of the old rank-four projection for that prompt. The full donor is the reference arm and can exceed that budget.

- **Global rank four** projects into the prior training-derived subspace.
- **Local gradient projection** projects the donor onto the original prompt's gradient direction and caps the edit norm.
- **Path gradient projection** projects the donor onto the averaged gradient direction and caps the edit norm.
- **Output weights projection** projects the donor onto the difference between the two vocabulary output vectors. It skips differentiation through the intervening layers.
- **Direct targeting** uses the desired name to set the sign of either the local gradient or the output weights, then spends the full budget.
- **Random control** uses a seeded random rank-four subspace at that same norm.

Choosing an edit from the donor and the score gradient is an intervention constructed for that prompt and scored tokens. It measures control of this readout. It does not establish a fixed rank-one circuit or a model of natural name binding.

## Reuse the unchanged prefix

The [suffix replay](../visuaml-client/voxel-replay/tools/residual_suffix.py) captures the activation and real decoder arguments at the intervention boundary from an ordinary forward. Subsequent trials call only the remaining blocks and the original final normalization. The experiment uses the two pinned CPU models with no key/value cache. Cached clean scores are checked against the full model on all 48 prompts per model. Every path projection edit is also independently executed through ordinary full-model hooks. Timing compares a warmed pretokenized 12-prompt batch against that same batch's already captured suffix. It excludes tokenization, prefix capture and gradient calculation.

The [receipt](../visuaml-client/voxel-replay/evidence/local-binding-gradients.json) stores the finite edit outputs, derivative approximation errors, direction variability, and replay checks.

## Local results

Both models preferred the expected name on all 48 prompts before editing. The entries below count preferences reversed toward the donor.

| Edit | GPT-2 small | Qwen2.5-0.5B |
| --- | ---: | ---: |
| Full donor | 48/48 | 48/48 |
| Global rank four | 5/48 | 0/48 |
| Equal-norm random | 0/48 | 0/48 |
| Output weights projection | 24/48 | 32/48 |
| Local gradient projection | 45/48 | 47/48 |
| Path gradient projection | 48/48 | 48/48 |
| Targeted output weights | 25/48 | 38/48 |
| Targeted local gradient | 48/48 | 48/48 |

The path projection used an average edit norm of 24.10 in GPT-2 and 6.89 in Qwen. The corresponding global rank-four norms were 29.96 and 7.89. Nevertheless, across prompts the path directions needed seven singular vectors to explain 90% of their squared norm in either model. The top four accounted for 72.9% and 61.7%. These are measurements of the sampled direction sets, and a one-dimensional intervention on each prompt can reuse a different direction each time.

The tangent predicted the full donor score change with mean absolute errors of 1.334 and 1.027 logit units. Five samples along the path reduced those errors to 0.0339 and 0.0229. This measures fidelity to the finite activation intervention, with the actual full donor scores as the reference.

The [donor-free edit study](LOCAL_BINDING_ADJOINT.md) tests which parts of the direction can be estimated from training prompts and from the normalization formula, with no held-out donor state.

All 96 cached clean scores and all 96 cached path-projection scores matched their full-model counterparts exactly. The saved forward-only timings were 297.0 ms for a full GPT-2 batch and 42.5 ms for its cached suffix, and 704.8 ms versus 507.8 ms for Qwen. The rerun gave 372.4 ms versus 47.4 ms for GPT-2 and 645.1 ms versus 70.8 ms for Qwen. The Qwen timing was particularly variable. These small samples measure warm replay of a fixed batch on this CPU. End-to-end edit time also includes prefix capture and the five gradient evaluations.

## Reproduction

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
python visuaml-client/voxel-replay/tools/evaluate_local_binding_gradients.py --write
python visuaml-client/voxel-replay/tools/evaluate_local_binding_gradients.py --reload
```

Reload compares deterministic results and omits timing fluctuations.
