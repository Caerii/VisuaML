# Transporting an intervention between independently trained circuits

The preceding [motif-harvest study](SWITCHED_PROGRAM_DISCOVERY.md) recovered the same observable rule from authored neural circuits with different implementations. This experiment independently trains 18 switching networks on next-tensor targets. It then asks whether a causal edit measured in one trained network predicts the response in another.

## Training and certification

Each network has two full-rank-capable linear encoder and readout pairs, plus independently initialized phase logits that select a branch. The training loss receives integer-valued next-tensor targets before modular wrapping. It receives no labels for the branch, guard, or weights. There are three generating motifs and six seeds per motif. Widths are 6, 8, and 10. The phase selector is initially soft and becomes hard during training. An L-BFGS refinement then improves the factor weights on the same observations with routing held fixed. Both optimizer stages are saved.

A low average training loss cannot certify a rounded computation. For each output row the verifier treats the stored floating-point parameters as exact dyadic numbers, multiplies the factors as rationals, then checks the minimum and maximum deviation from a rounded affine map over the entire input cube. Each input is an integer from 0 through 16. The extrema follow from the signs of the individual coefficient errors. The checker adds a floating-point roundoff allowance and requires the bound to stay below half an integer. It verifies the discovered phase and update rule through the existing probe and certificate interface only after the rounding check passes. Separate multi-step executions exercise the live rounded network.

## The transfer law

Suppose two implementations use a common external state and both readouts factor through the same observable function of that state. Decode the edited source activation to the external state and re-encode it for the target. The target then reproduces the source observable on that edit. When an intermediate representation can be decoded back to the same state, transporting through it gives the same answer as transporting directly.

For the fitted linear encoders the practical intervention is to solve for the external perturbation represented by a source ablation, then encode that perturbation using the target's encoder. The intervention prediction uses the source response and the two encoders. The target readout is exercised after the prediction. Two controls zero the same numbered target unit or copy a scaled edit at that index. The learned networks use dense hidden bases, so a source neuron generally maps to several target neurons.

The Lean file proves the exact transport law and composition property from their factorization assumptions. It also checks an integer error-bound lemma for the difference between two intervention responses. The empirical test uses trained floating-point networks. The exact motif certificate applies to the rounded dynamics on integer states. The latent edits can leave that state domain, so their transfer accuracy is measured separately. These models are small supervised switching systems with invertible encoders. Establishing a shared state space for ordinary pretrained networks remains a separate research question.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
python visuaml-client/voxel-replay/tools/evaluate_trained_motif_transfer.py --write
python visuaml-client/voxel-replay/tools/evaluate_trained_motif_transfer.py --reload
lean +leanprover/lean4:v4.35.0 visuaml-client/voxel-replay/proofs/LatentTransport.lean
```

## Local results

The original Adam fit passed the whole-cube rounding bound for 14 of 18 networks. The refinement brought all 18 within the bound, with a worst case of 0.00330 against the limit of 0.5. The transformer recovered and exactly verified the intended switching motif from all 18 networks. The three catalogue entries each have six independently trained sources. An independent vectorized check also exercised all 129,024 phase-and-corner states across the 18 models.

The intervention test used 45 same-motif network pairs with 64 edits per pair. Each trial computed the target effect by rounding its output before and after the edit, taking the difference modulo 17, and comparing with the measured source effect. The corresponding comparison of rounded raw deltas gave the same totals.

| Target edit | Matching effects |
| --- | ---: |
| Decode into shared state and re-encode | 2,879/2,880 |
| Zero the same numbered target neuron | 10/2,880 |
| Copy a scaled edit into the same numbered target neuron | 180/2,880 |

The largest raw transported error across any output coordinate was 0.00333. One trial put a source response close enough to a half-integer for a small difference to change the rounded result. Saved weights reproduce the catalogue, search traces, and intervention outcomes.

[Raw traces and saved weight checksum](../visuaml-client/voxel-replay/evidence/trained-motif-transfer/results.json) · [Lean proof](../visuaml-client/voxel-replay/proofs/LatentTransport.lean)
