# Learning to split two identical attention gates

The previous study recovered multiplicative attention motifs and showed why a shared input hides which factor belongs to which branch. This study asks what that same symmetry does during learning. It reuses all 20 distinct factorable graphs from the motif index, freezes the message computations, and learns only the four scalar readout parameters. [Coupled motif study](COUPLED_MOTIF_GRAMMAR.md)

## Why an identical pair can stay identical

Write the two factors as `x − m − d` and `x − m + d`. The center is `m` and the signed half-gap is `d`. The gates multiply to `(x − m)² − d²` when they see the same input. Any differentiable loss that depends on the half-gap through this product therefore has gradient `∂L/∂d = 2d ∂L/∂s`, where `s = d²`. At `d = 0` this gradient is zero regardless of how much the new task wants the gates to separate. A gradient-descent step multiplies the old gap by `1 − 2η ∂L/∂s`. It can grow a tiny existing gap and leaves an exact zero in place. The same zero-gradient coordinate stayed fixed in the Adam runs when its moments started at zero. Related work studies plateaus induced by parameter symmetry in multilayer networks. [Fukumizu and Amari](https://pubmed.ncbi.nlm.nih.gov/10937965/) · [Lean proof](../visuaml-client/voxel-replay/proofs/GateGapLearning.lean)

Learning `s ≥ 0` directly allows a step away from zero. The checkpoint conversion `s = d²` preserves its predictions exactly. It describes the two factors as an unordered pair. The orientation still requires information that distinguishes the branches.

A separate full-batch gradient-descent audit held the other three coordinates fixed. Its locally linearized growth multiplier was 1.03136. Gaps initialized at 1e-8, 1e-5 and 1e-3 took 538, 314 and 165 steps to reach a half-gap of 0.14. The corresponding local predictions were about 533, 309 and 160 steps. An exact zero never crossed the threshold. The squared-gap coordinate crossed in two updates at the same normalized learning rate. In the full readout Jacobians, the median smallest singular value went from zero at `d = 0` to 3.41e-8 at `d = 1e-6`. The squared-gap chart was full rank for all 20 sampled graphs at the checkpoint.

## Training after a task switch

An independent scalar reference generates both stages. First we fit an identical-gate checkpoint from clean data. The next task changes the readout coefficients and asks for a new half-gap of 0.28 or 0.055. One condition adds label noise bounded by 0.0015. Clean evaluation uses fresh inputs with more tokens and channels. The fitted factors, seeded factors, and squared-gap arms use the same Adam settings and 1,400 full-batch updates, with fresh optimizer moments at the switch. The seeded factor starts at a half-gap of 0.015, while the squared-gap arm starts from the unmodified predictions. A negative squared-gap target tests the expressivity of real factors against an unrestricted polynomial fit.

| New task | Unmodified factor MSE | Seeded factor MSE | Squared-gap MSE |
| --- | ---: | ---: | ---: |
| Half-gap 0.28 | 1.11e-6 | 9.49e-33 | 5.95e-33 |
| Half-gap 0.055 | 2.75e-9 | 7.75e-33 | 1.35e-32 |
| Half-gap 0.28 with noisy labels | 1.14e-6 | 7.79e-9 | 7.52e-9 |
| Negative squared gap | 9.22e-7 | 8.82e-7 | 9.22e-7 |

The table gives median clean test MSE over 20 graphs. The seed shifted the checkpoint's largest tested output by up to 1.27e-4. Switching to squared-gap coordinates changed those outputs by exactly zero. The irreducible control retained a measurable error in every real-factor arm, while the unrestricted polynomial reached numerical precision. The experiment measures continuity at the switch. The newly trained system is then expected to change its behavior to fit the new task.

## Eight interventions restore the signed gap

When the factors see independent inputs `u` and `v`, swapping those inputs changes the product by `2d(u − v)`. This gives the original factor coordinates a training signal for the signed half-gap even at zero. The experiment replaces eight of the 270 ordinary labels with measurements at independently shifted gate inputs while keeping the messages fixed. It chooses coordinates by the magnitude of the message product. The two orientations occur equally often across graphs. All policies start from the same checkpoint for this comparison except the seeded control.

The port-trained factor learned the right assignment on **20 of 20 graphs in each of the three factorable tasks**. The squared-gap arm with a fixed positive branch convention got 10 of 20. In the noisy task the port-trained model had median MSE of 6.99e-9 on independent gate inputs, versus 6.90e-6 for the positive-branch squared-gap model. Its median shared-input MSE was 5.58e-9. All near-split signs were correct, although the worst near-split independent-input MSE reached 1.56e-7. This experiment requires access to the individual gate inputs and applies to the recovered synthetic readouts.

## Reproduce locally

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python visuaml-client/voxel-replay/tools/evaluate_multiplicative_gate_learning.py --reload
lean +leanprover/lean4:v4.35.0 visuaml-client/voxel-replay/proofs/GateGapLearning.lean
```

[Checkpoint, optimizer, and independent-input measurements](../visuaml-client/voxel-replay/evidence/multiplicative-gate-learning.json)

[The local Qwen study](LOCAL_QWEN_GATE_TRANSPORT.md) follows the product identities into a pretrained gated MLP and measures how the downstream decoder changes their effects.
