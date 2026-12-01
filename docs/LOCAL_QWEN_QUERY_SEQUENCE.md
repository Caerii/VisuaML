# Sequential query protection in Qwen

The [GPT-2 study](LOCAL_GPT2_QUERY_SEQUENCE.md) used local score gradients to protect earlier tasks while fitting a new query update. This replication asks which parts of that behavior transfer to Qwen2.5-0.5B.

## What transfers

The two checkpoints see the same name, capital, and opposite tasks in the same two orders. They use the same prompt splits, per-stage norm budget, and fitting schedule. The comparison includes the unrestricted update, generic protection, and protection refreshed from earlier-task margins. Each run trains only a shared query offset at the last input token of the final block. Pretrained weights stay frozen. The Qwen runner checks cached score predictions against a live hook on the native query projection.

The attention replay has a model-specific preparation step. GPT-2 has one packed query, key, and value projection. Qwen has separate projections, rotary position encoding, and grouped-query attention. To fit a raw query offset, the Qwen replay rotates each key at its own position and expresses it in the raw query's coordinate frame at the readout. This uses `⟨Rδ, k⟩ = ⟨δ, Rᵀk⟩` for the readout's rotary map `R`. It then expands the grouped keys and values to the corresponding query heads. The fit still changes the clean attention probabilities by an exponential score shift and passes the result through the original output projection, MLP, and final normalization. Lean checks the transpose identity for each rotary pair. [Lean identities](../visuaml-client/voxel-replay/proofs/SingleTokenAttentionLaw.lean)

The comparison keeps the fitting procedure matched within each model. The query sizes, scales, pretrained margins, and token embeddings differ across architectures. A norm of 4 therefore does not imply the same amount of functional change in the two checkpoints.

## Results

Refreshing reduced earlier training-margin movement on all six Qwen comparisons with the unrestricted policy, by 4.7× to 35.1×. For example, the final names-first update moved earlier name margins by 0.389 logits RMS without protection and by 0.0111 with refreshing. The improvement was consistent on the examples used to form the guard. Held-out retention was more mixed.

The table reports final held-out loss minus the loss immediately after the earlier task was learned. Positive values indicate that an earlier gain eroded. Negative values indicate further improvement.

| Qwen comparison | Unrestricted | Generic protection | Refreshed task protection |
| --- | ---: | ---: | ---: |
| Names learned first | +0.000532 | +0.000094 | −0.000089 |
| Capitals second, names first | −0.000044 | −0.000017 | −0.000004 |
| Opposites learned first | −0.000899 | −0.003960 | +0.001434 |
| Capitals second, opposites first | +0.000073 | +0.000027 | +0.000018 |

Refreshing lowered unrelated full-vocabulary drift by 1.56× and 1.65× versus unrestricted Qwen updates in the two orders. The matching GPT-2 reductions were 9.22× and 10.36×. The generic guard alone gave a slightly larger reduction in the Qwen names-first run. In both checkpoints, all final policies retained their baseline two-choice accuracy counts. This comparison measures stability and score margins on small prompt sets.

## Reproduce locally

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
python visuaml-client/voxel-replay/tools/evaluate_local_qwen_query_sequence.py --reload
lean +leanprover/lean4:v4.35.0 visuaml-client/voxel-replay/proofs/SingleTokenAttentionLaw.lean
```

[Qwen stages and measurements](../visuaml-client/voxel-replay/evidence/local-qwen-query-sequence.json) · [GPT-2 stages and measurements](../visuaml-client/voxel-replay/evidence/local-gpt2-query-sequence.json)

The [routing experiment](LOCAL_QUERY_ROUTING.md) uses separate query updates for the three tasks and tests whether a learned router can keep unrelated prompts unedited.
