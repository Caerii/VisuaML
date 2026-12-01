# What small forward probes can tell us about a model edit

A language model scores two possible names for the next token. Can we change which name it prefers by nudging one internal activation while keeping three other score differences steady? This tests whether a small set of directions learned on one group of prompts is useful on fresh prompts. It also tests where that reuse breaks down.

## How the experiment works

The activation is the vector at the last token after block 9 in GPT-2 and block 21 in Qwen2.5-0.5B, using zero-based numbering. Each model learns four directions from the part of the training gradients left after accounting for the model's final normalization. A fresh prompt contributes a fifth direction from the same normalization calculation. The random control keeps that fifth direction and substitutes four seeded random directions for the trained ones. Both controls use orthonormal bases of the same size.

To see what moving in one direction does, the probe runs the model's remaining blocks with a small positive nudge and again with a small negative one. Divide the score difference between those runs by twice the nudge size to estimate a slope. Each run gives slopes for the target and protected scores together. Five directions take ten forward suffix evaluations per basis, plus the clean and edited evaluations. The forward variants use neither a donor activation nor a backward pass on the held-out prompt to choose an edit. Training the basis does use gradients. Exact held-out gradients serve as controls.

For the guarded edit, the method projects the target slope into the part of the five-dimensional space where the three protected score differences have zero slope. The first-order target improvement is governed by how much of the target slope survives that projection. All edits use the same norm within each model, half the relative budget from the prior study. The finite edit can still move protected scores because the local slope only predicts changes near the starting point. A separate audit measures ten vocabulary scores whose values are excluded from choosing the edit. [Prior donor-free study](LOCAL_BINDING_ADJOINT.md)

## Results on the local models

Each model used 48 held-out prompts. All 48 initially preferred the intended name over its paired alternative. RMS is the root-mean-square score shift within each prompt, averaged over prompts. The audit subtracts the mean shift of its ten scores before computing RMS.

| Edit | GPT-2 reversals | Qwen reversals | GPT-2 protected RMS | Qwen protected RMS | GPT-2 audit RMS | Qwen audit RMS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Normalization direction | 7 | 11 | 0.169 | 0.229 | 0.141 | 0.215 |
| Exact gradient | 42 | 35 | 0.391 | 0.411 | 0.369 | 0.412 |
| Exact gradient with guard | 42 | 35 | 0.096 | 0.124 | 0.354 | 0.410 |
| Trained forward directions | 28 | 26 | 0.282 | 0.377 | 0.305 | 0.371 |
| Trained forward directions with guard | 12 | 8 | 0.059 | 0.062 | 0.266 | 0.292 |
| Random forward directions | 7 | 11 | 0.177 | 0.236 | 0.143 | 0.220 |
| Random forward directions with guard | 4 | 1 | 0.017 | 0.017 | 0.120 | 0.208 |

The trained directions captured 64% and 71% of squared target-gradient length, versus 20% and 38% for the random controls. The mean relative error of the five estimated target slopes against exact derivatives was below 0.17% in both trained cases. At the full edit size, the guarded target-score prediction missed the observed change by 0.418 and 0.383 logits on average. The guard reduced protected RMS by 79% and 84% compared with the corresponding unguarded edits, while the separate audit improved by 13% and 21%. For all 96 trained guarded edits, the cached suffix produced the same target scores bit for bit as injecting the edit during a full model run.

For motif discovery, the transferable object here is a direction space within a model. Its value depends on which output is being moved, which scores are protected, and at what radius the local approximation is used. The two models learned their spaces independently. The experiment measures preference between two candidate names and changes to selected vocabulary scores. It does not measure general text generation or execution speed. For architecture search, the closest existing parallel is the residual composition study, where directional alignment predicted performance on one synthetic task family and the source motif-family prior added no measurable gain. [Spectral composition study](SPECTRAL_COMPOSITION.md) · [Tensor Spectral NAS proposal](https://chatgpt.com/share/6b0e6d2c-4f3c-83ea-aa88-3043c110356e)

## Reproduce locally

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
python visuaml-client/voxel-replay/tools/evaluate_local_binding_forward_probes.py --reload
```

The command uses the two pinned local model snapshots and the frozen calibration in the prior evidence. [Measurement receipt](../visuaml-client/voxel-replay/evidence/local-binding-forward-probes.json)
