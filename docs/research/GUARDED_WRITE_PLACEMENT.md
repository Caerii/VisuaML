# When does a later memory write help?

A later intervention can be easier because fewer background writes act on it. That explanation needs two conditions. The later slot must admit the transported earlier edit, and the comparison must use a fixed future computation.

## A placement law for recurrent state

For a fixed gated-delta step, the difference between clean and edited state evolves under the linear map
`A = a(I - β k kᵀ)`. If the key norm is at most one and both gates are in [0, 1], the eigenvalues of A are in [0, 1]. Applying A to the columns of a state perturbation can only decrease its Frobenius norm. The same is true of a product of these steps.

Let an early edit have dose at most d. Carry the edit through the intervening steps and add the carried perturbation at the late point instead. Its dose is still at most d, its rank has not increased, and all reads from that point onward see the same state if the subsequent operands are fixed. Therefore the best reachable guarded gain at the late point is at least the best early gain, provided that the late action space contains every transported early edit. The Lean lemma checks the budget-and-guard implication given these transport premises. The spectral argument above establishes nonexpansion for the stated normalized delta operators.

This gives a concrete limit. In two dimensions, take a target read along the first coordinate. Let the transition preserve that coordinate and shrink the second. If early writes can use only the first coordinate and late writes can use only the second, the attainable gain drops to zero. The operator still contracts. The permitted direction changed. Likewise, a late write cannot retroactively guard reads between the two placement times.

## Trained hybrid models

We replayed 576 fresh episodes across nine prior hybrid checkpoints. The early write happened after record five; the late write happened after all fourteen. A rank-one .8-dose edit maximized the replacement-versus-old contrast while leaving every score at three declared guard reads fixed. The calibration used the original query chart. A separate read used a new chart with the same record identities. We also compared the raw target-contrast gain when each side could use just one local key direction, without guard constraints in this additional comparison.

| Training objective | Episodes | Mean early gain per unit | Mean late gain per unit | Fresh-chart joint, early | Fresh-chart joint, late |
| --- | ---: | ---: | ---: | ---: | ---: |
| Recall | 192 | 0.672 | 0.926 | 0 | 1 |
| Local editability | 192 | 0.773 | 0.931 | 179 | 186 |
| Cross-context editability | 192 | 0.776 | 0.932 | 181 | 188 |

The late guarded optimum had greater gain in all 576 episodes. With one local key direction per slot, the late gain was lower in 574. This distinguishes contraction of a writable state from access to the right direction. In the recall-only models, the gain increased without recovering behavior reliably. A reachable margin change still has to overcome the original model scores. The independent Torch replay reproduced the predicted contrast and fixed-chart guard reads to within 1.6e-7. All 576 episodes are in the denominators. For each objective, 191 of 192 fresh-chart rows also recalled all original labels before editing.

## Native Qwen comparison

The native Qwen test controls the Frobenius norm of the actual BF16 cache difference after quantization. Old notebook-token slots and the final two distractor slots use the same attention heads, fields, calibration text, and objectives. The primary dose is 14. The single-Jacobian arm tests 8 and 20 as secondary doses. At 14, the fitted directions are also exchanged between positions in their stored tensor coordinates. This exchange measures the combined effect of reusing a direction in another slot, including positional encoding. It is not a rotary-rebased transfer.

This comparison keeps the replacement out of the intervening text. The old archive code differs from both notebook codes. The native model must recall all three original answers before inclusion. We separately tag the previously successful Chile prompt and use three new answer-free continuations for every included case. The original iterative optimizer is also refit on that earlier prompt at the same dose in both locations. The other directions are generated from a single guard-constrained linearization, which is cheaper and a different estimator.

We batch the greedy readouts. A minimum winning gap of 0.25 or less, or a predicted joint pass, triggers a separate serial native replay. The serial result replaces the batched result where checked. The receipts record any token disagreements and identify which records received serial validation.

### Matched-dose results

Ten of the twelve starting contexts met the clean recall gate. Both excluded contexts were from Mexico. Each included context was scored on the three new continuations, giving 30 probes per linear arm. The largest difference between a nominal dose and its realized BF16 edit norm was 0.045%.

| Arm | Old archive and country both exact | Replacement and both old answers exact |
| --- | ---: | ---: |
| Unmodified | 30/30 | 0/30 |
| Rebuilt from corrected text | 29/30 | 29/30 |
| Notebook slots, dose 8 | 21/30 | 0/30 |
| Recent slots, dose 8 | 30/30 | 0/30 |
| Notebook slots, dose 14 | 12/30 | 0/30 |
| Recent slots, dose 14 | 29/30 | 0/30 |
| Notebook slots, dose 20 | 6/30 | 0/30 |
| Recent slots, dose 20 | 26/30 | 0/30 |
| Notebook slots with recent direction, dose 14 | 20/30 | 0/30 |
| Recent slots with notebook direction, dose 14 | 20/30 | 0/30 |

The initial notebook-slot direction had a steeper predicted target-margin slope for both answer tokens on every included context. At dose 14 its mean first-token margin across the continuations was larger in nine of ten contexts. That stronger response came with more damage to the old answers. Exchanging directions gave both placements 20/30 protected pairs, so the preservation difference depends on the placement and the direction it elicited. These particular one-step proposals recovered no complete replacement even before the guard requirement. The refitted Chile directions also passed no new joint probes at 14.

The primary and secondary runs performed 173 serial checks across the 318 probe cells. Twelve had a token difference, and the published counts use the serial results in those cells. Untested batched failures retain the numerical limitations of the batched inference.

### Original Chile continuations and component controls

After the new continuations were scored, we refit the Chile pair again and checked its four original held-out continuations. At a realized dose of about 14, both placements missed the replacement on all four. At 20, the recent slots recovered the complete replacement on all four, whereas the notebook slots missed all four. The recent edit kept both old answers on one of those four. The previously reported patch at its natural norm of 19.88 kept both on two, so exact guard success was sensitive even to this small dose change. Rebuilding from the corrected text passed two of four jointly.

For the recent edit at 20, we then copied only the changed key records, or only the changed value records, at their original BF16 values from the full patch. Neither component recovered the full code on any of the four reads. The key-only component had norm 11.84, and the value-only component had norm 16.12. This identifies joint key/value dependence at the realized component amplitudes on this case. The experiment does not compare independently reoptimized single-component edits at dose 20.

## Reproduce

From the voxel replay directory, use a Python environment with VisuaML's backend on its import path and the same local Qwen3.5-0.8B Base checkpoint.

```powershell
python tools/bench_hybrid_guarded_placement.py evidence/local-x6-hybrid.pt hybrid-placement.json
python tools/bench_qwen_matched_cache_placement.py $qwen evidence/local-s-attention-code-edit.json qwen-placement.json
python tools/bench_qwen_chile_dose_recheck.py $qwen evidence/local-s-attention-code-edit.json chile-recheck.json
lean proofs/EditCompositionGuard.lean
```

[Hybrid results and motif records](../../visuaml-client/voxel-replay/evidence/local-hybrid-guarded-placement.json)

[Qwen matched-dose results](../../visuaml-client/voxel-replay/evidence/local-qwen-matched-cache-placement.json) · [Chile dose and component recheck](../../visuaml-client/voxel-replay/evidence/local-qwen-chile-dose-recheck.json)