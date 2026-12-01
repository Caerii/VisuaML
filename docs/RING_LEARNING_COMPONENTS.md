# Separate attention signals for what changes under reflection

The [previous comparison](ATTENTION_SEARCH_TRANSFER.md) found that symmetric ring attention had an irreducible error when a task asked about direction. Giving a single pooled signal a direction recovered some of that information and degraded the part of the prediction that should stay the same. Here the two parts get their own streams and their own parameters.

The reusable [ring operation](../visuaml-client/voxel-replay/tools/ring_attention.py) computes a weighted neighbor sum and a weighted directional difference. Rotate the ring and both outputs rotate with it. Reverse the ring and align the two outputs. The sum stays the same, while the difference changes sign. The operation assumes the weights themselves transform with the input. Self edges and diametrically opposite edges make zero contribution to the difference because neither has a unique orientation.

Each learner has two equally sized streams and 65 parameters. The symmetric control gives both streams neighbor sums. The direction-mixed control gives both streams the same type of directional mixture. With these masks it retains one side of the neighbor pair. The separate learner uses one reflection-even stream and one reflection-odd stream. Only the even stream has a readout bias. Multiplying a directional difference by a token-local feature keeps it directional, since the local feature moves with its token when the ring reverses.

## Why the two parts can learn independently

For a prediction and its aligned reflection, call the average error **e** and the half-difference **o**. The two individual errors are **e + o** and **e − o**. Their mean squared loss is exactly **e² + o²**, because the cross terms cancel. On paired examples, a model with disjoint parameters for its two streams therefore has two separate objectives. Changing a target's directional part changes only the directional gradient. Wherever the derivatives exist, the mixed Hessian blocks for the two parameter sets are zero. Shared trainable parameters or unpaired examples can remove that separation.

The [Lean check](../visuaml-client/voxel-replay/proofs/AttentionReflection.lean) verifies the scalar identity and the vanishing mixed finite difference after clearing denominators over integers. The corresponding real identity follows by expansion. The local replay changes either target component and checks that the other stream's gradient stays unchanged to float64 tolerance. A separate scalar-loop implementation checks the messages, including even rings with a diametrically opposite token.

## Training and adaptation

The fresh-model comparison uses four independently implemented target rules. They include a gated direction difference, input-dependent routing, a two-distance directional rule, and a symmetric control. Each mode is trained on the same examples with the same initialization for its corresponding stream. We run four seeds and two attention normalization rules per target family. Fresh fits train for 120 steps using 64 examples and their reflections at ring length 9. Testing uses new examples at lengths 9 and 24.

In the adaptation experiment a model first learns a shared neighbor-average task at ring length 7. It then gets only 16 examples at length 11 from one of two tasks that retain that average and add a directional component. Both adaptation policies use the same 72 steps and unpaired observations. The protected policy freezes the original stream and trains the directional stream. The joint policy updates both streams. We measure retention and target error on fresh rings at length 24. The protected guarantee applies to the stored even output, while the full prediction can change through its new directional output.

## Results on longer rings

| Task | Symmetric streams | Direction-mixed streams | Separate streams |
| --- | ---: | ---: | ---: |
| Gated difference | 0.563 | 0.718 | 0.494 |
| Signed routing | 0.795 | 0.417 | 0.527 |
| Two distances | 0.753 | 0.808 | 0.735 |
| Shared neighbor signal | 0.204 | 0.390 | 0.199 |

The entries are median paired test MSE at length 24 over eight fits per cell. Separate streams reduced median directional error on all three directional families, with paired improvements in seven of eight gated-difference fits, eight of eight signed-routing fits, and four of eight two-distance fits. On the gated difference, directional error fell from 0.359 to 0.279 while the shared error stayed near 0.20. The direction-mixed control remained stronger on signed routing. Parameter counts match, and the architectures differ in how they combine their features.

The continuation reproduced bitwise-identical outputs from the protected stream in all 16 adaptation runs. Directional error on the new task improved in 10 of 16 runs, with the median falling from 0.462 to 0.315. Joint adaptation achieved the same median directional error to three decimal places and a lower median full target error, 0.478 against 0.574. It changed the stored shared output by a median squared difference of 0.0264 while improving that output's median accuracy on the old task.

Keeping the original stream intact preserves its answer when the old task calls for that stream alone. If both streams are active on the old task, median error rises from 0.266 before adaptation to 0.474 after protected adaptation. There is a concrete reason to represent task context: on the same input the old target is the shared signal and the new target includes the difference. With equal weight on the two tasks and no context, the squared-error optimum averages their answers and incurs one quarter of the mean squared target difference. That loss comes from the ambiguity even if both circuits are known exactly. This experiment uses known task scope to examine preservation and leaves automatic routing untested.

The [demonstration routing experiment](RING_CONTEXT_ROUTING.md) tests automatic selection among frozen learned streams using noisy worked examples.

The primitive matched the scalar reference to `3.56e-15`. Changing only one target component changed the gradient of the other parameter set by at most `4.17e-16` on paired observations. Four protected adaptation groups are discoverable via `RING_LEARNING_SIGNATURE`, with the target family and attention weighting rule available as tags.

## Local reproduction

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python visuaml-client/voxel-replay/tools/evaluate_ring_learning_components.py --write
python visuaml-client/voxel-replay/tools/evaluate_ring_learning_components.py --reload
lean +leanprover/lean4:v4.35.0 visuaml-client/voxel-replay/proofs/AttentionReflection.lean
```

The [receipt](../visuaml-client/voxel-replay/evidence/ring-learning-components.json) stores the seeds, losses by component, source drift, rotation checks, and gradient isolation checks.
