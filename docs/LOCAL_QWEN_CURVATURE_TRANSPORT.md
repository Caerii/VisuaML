# Where Qwen creates a nonlinear score response

Opposing edits to two gate paths in Qwen2.5-0.5B cancel their linear terms at the product. The earlier experiment showed that doing each edit separately and combining their final scores also picks up curvature from the rest of the network. This experiment traces that extra response through attention, the feed-forward layers, and the final normalization. [Gate transport study](LOCAL_QWEN_GATE_TRANSPORT.md)

## Comparing two separated paths with their average

One run scales only the gate activation up and another scales only the up projection down, using the same 64 channels as the original experiment. This produces approximately equal and opposite residual changes at the last token of block 17 or 21. For each downstream stage, we record the difference between the midpoint of the two edited activations and the clean activation. Call it `Dᵢ`. A locally linear stage transports a midpoint like any other displacement. A nonlinear stage can add to it or subtract from it.

To compare displacements at different stages, compute the gradient `gᵢ` of the clean final name score with respect to the activation at each cut. This gives all cuts a common unit, the name-score margin in logits. Define the transported value `Pᵢ = gᵢ · Dᵢ`. The increment `Pᵢ₊₁ − Pᵢ` measures the part of the midpoint response created at that stage, weighted by the downstream score gradient. The chain rule gives the equivalent expression `gᵢ₊₁ · (Dᵢ₊₁ − Jᵢ Dᵢ)`, where `Jᵢ` is the local Jacobian at the clean path.

The increments telescope. At the last cut, the name readout is linear, so the sum plus the small input imbalance equals the actual score midpoint. The previous experiment’s mixed-minus-paired score discrepancy equals minus twice this midpoint response. The sum is an accounting identity. It does not by itself prove that any one stage dominates. Lean checks the telescoping identity. [Lean check](../visuaml-client/voxel-replay/proofs/ScoreInnovationTransport.lean)

## Checking where the response comes from

The code selects the strongest stages by their RMS increment on training prompts. It then measures how much of the full midpoint response the chosen stages reconstruct on 48 held-out prompts for each origin and two edit sizes. The local decomposition includes both the attention and MLP residual outputs in each downstream decoder block, then the final RMS normalization. It uses the full activations and their score derivatives.

The score derivative assigns a linear approximation to downstream transport of each stage's increment. As an independent check on the strongest stage selected during training, we take the actual midpoint activation before or after that stage and run the original remaining layers from each cut. The difference is a finite continuation result. It tests whether the clean derivative correctly captures the direction and magnitude of that stage's score contribution where we care about it.

## Local results

The main comparison uses opposing scales of 0.5. The table gives the scale of the final midpoint response and the approximation error when keeping only the strongest single stage selected on training prompts. A residual fraction above 1 means the one-stage prediction has more error than predicting zero.

| Edit starts after | Strongest stage on training and held-out prompts | Final midpoint RMS | One-stage residual fraction | Finite cut relative error |
| --- | --- | ---: | ---: | ---: |
| Block 17 | Final RMS normalization | 0.0270 | 1.418 | 1.70% |
| Block 21 | Block 22 feed-forward network | 0.0442 | 0.310 | 1.60% |

The input mismatch was below 2.1e-7 logits RMS in both cases. The larger terms therefore appeared in the downstream decoder. The resulting effect reproduces 19.3% and 47.2%, respectively, for the earlier interaction discrepancy relative to the paired edit. Predicting the larger effect by multiplying the smaller-scale response by four gave relative RMS errors of 3.2% for block 17 and 3.9% for block 21.

The largest term had a different role in the two paths. For block 17, final normalization's contribution opposed the sum of all earlier stages, with a cosine similarity of −0.79 across the held-out prompts. Including it reduced the magnitude of the running score change on 34 of 48 prompts. For block 21, the largest feed-forward contribution was more representative of the total. In both cases the independently replayed finite cut matched the derivative-based contribution's sign on all 48 prompts.

Ranking stages independently and choosing them jointly gave different results for the block 17 edits. Selecting the set of three that minimized training reconstruction error left 88.5% of the held-out RMS response unreconstructed at the larger scale. Selecting the three largest training contributions left 73.9%. For block 21 the two selection methods chose the same three stages and left 30.9%. A sparse group tuned on training prompts did not improve held-out reconstruction at either origin.

This analysis is specific to the chosen score, edit, checkpoint, and stage boundaries. The stages account for how the signal is created and canceled along those two paths. They do not specify the individual neurons or mechanisms inside each stage.

## Reproduce locally

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
python visuaml-client/voxel-replay/tools/evaluate_local_qwen_curvature_transport.py --reload
lean +leanprover/lean4:v4.35.0 visuaml-client/voxel-replay/proofs/ScoreInnovationTransport.lean
```

[Per-prompt midpoint and stage contributions](../visuaml-client/voxel-replay/evidence/local-qwen-curvature-transport.json)

[The block 22 midpoint study](LOCAL_QWEN_MLP_MIDPOINT.md) resolves its feed-forward response into normalization, activation, and path co-movement and checks the terms by intervention.
