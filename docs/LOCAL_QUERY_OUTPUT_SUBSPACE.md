# Choosing a small intervention by what it does to the output

The [activation subspace experiment](LOCAL_QUERY_INSTRUCTION_SUBSPACE.md) found four useful donor directions in Qwen and little transfer in GPT-2. It ranked directions by how much of the activation difference they captured. This experiment chooses directions using the effect they are predicted to have on the model's next-token distribution.

## The local objective

For a clean receiver, let `d` be the donor-minus-receiver residual. Let `g` be the negative gradient, at the receiver, of the KL from the donor's output distribution to the receiver's distribution. The first-order predicted decrease in KL when a rank-four orthogonal projector `P` restricts the swap is `gᵀ P d`.

Average this expression over the training pairs and both swap directions. The objective is `tr(P S)`, where `S` is the average of `(d gᵀ + g dᵀ) / 2`. For a symmetric matrix, the optimal rank-four projector spans the four leading eigenvectors. In the eigenbasis, the diagonal of an orthogonal projector has entries between zero and one that sum to four. Assigning those weights to the four largest eigenvalues attains the maximum. This is an exact statement about the specified first-order objective.

The gradients come from differentiating the cached native suffix. The output-space vector is the difference between donor and receiver probabilities multiplied by the checkpoint's vocabulary projection. The runner checks the selected projector's predicted training improvement against the eigenvalue sum and the activation-only control. Neither quantity uses held-out prompts.

## Held-out test

All arms leave out one task family at a time, then intervene on that family's new items and instruction wording. They use the same late block and aligned fragment readout as the earlier experiment. The activation-only arm must match the earlier rank-four receipt. The output-aware directions are tested at their natural projected size and in a second arm rescaled to the activation-only perturbation length on each receiver. The latter compares directions at the same per-prompt size.

The first-order objective is local, while final scores come from complete native forwards after a finite edit. The projected edit can overstep, leave the local predictive regime, or generalize poorly. Comparing predicted and actual KL changes helps identify those limits.

## Results

Each number is the percentage of the clean next-token distribution gap to the donor closed by the intervention. Negative values indicate movement away from the donor.

| Model | Held-out family | Activation-only directions | Output-aware directions | Output-aware at matched size |
| --- | --- | ---: | ---: | ---: |
| GPT-2 | Names | −0.7% | −9.2% | −20.8% |
| GPT-2 | Capitals | 3.7% | 32.0% | 30.6% |
| GPT-2 | Opposites | 1.3% | 2.5% | 0.7% |
| Qwen | Names | 24.4% | 33.9% | 33.7% |
| Qwen | Capitals | 66.4% | 70.1% | 73.2% |
| Qwen | Opposites | 71.4% | 75.8% | 78.0% |

Output-aware selection improved all three Qwen families at matched size. In GPT-2 it recovered a substantial effect for capitals and worsened the names result. The unscaled output-aware edits used less of the original donor activation energy than the activation-only directions in every family. The GPT-2 names failure was already visible in the held-out first-order prediction. On capitals the positive first-order prediction translated into a smaller finite gain. The training optimum describes a local linear objective; a useful finite intervention still depends on transfer and the downstream response.

## Reproduce locally

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
python visuaml-client/voxel-replay/tools/evaluate_local_query_output_subspace.py --reload
```

[Training objectives, held-out effects, and matched-size controls](../visuaml-client/voxel-replay/evidence/local-query-instruction-output-subspace.json)
