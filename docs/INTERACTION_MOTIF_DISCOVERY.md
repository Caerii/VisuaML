# Discovering when inputs have to act together

The [single-token experiments](RING_SCOPE_DISCOVERY.md) locate inputs that can move an output. They leave a question with direct implications for architecture search. Can the model handle those inputs in separate streams and add the results, or does the effect of one input change with the value of another?

## The intervention

Measure the output four times with the two ports off, each alone, and both on. Subtract both individual responses from the joint response, then add back the baseline. Any sum of separate functions of the two ports cancels. A product generally survives. With a pointwise observation error of at most ε, a contrast larger than 4ε in magnitude proves that the true contrast is nonzero. Every additional differenced port doubles the bound. A nonzero contrast on a set rules out representing that slice of behavior as a sum of terms that each omit at least one of its ports.

The [Lean proof](../visuaml-client/voxel-replay/proofs/InteractionContrast.lean) checks additive separation and the noise arithmetic over integer outputs. The corresponding real statements follow by the same cancellation and inequalities. The additive result concerns all anchored rectangles of a two-block function on a product domain. Finite testing only witnesses nonzero effects on the measured slice. In the exact control, a pair's contrast is zero when a third port is held at zero, changes to −0.375 with the third port held at one, and has an anchored three-way contrast of −0.1875. This is why a low-order scan alone can miss an entire computation.

The [intervention implementation](../visuaml-client/voxel-replay/tools/interaction_contrast.py) reuses measurements across overlapping subsets. With five ports and ten probe points, scanning through arity three used 260 response evaluations instead of 1,300 from measuring each contrast independently. Extending through arity four used 310 instead of 2,100. These are response counts for this protocol. Positive evidence stores the active port levels and the signed contrast.

## From a witnessed interaction to a portable motif

Each witnessed edge names ports that can act jointly. A readout gets tensor-product features over just those ports. A dictionary of identity, square, and a fixed tanh supplies the per-port features. The compared fits use the same 144 training examples, 192 validation examples, and five ridge choices. The controls fit additive terms on the same observed ports, shuffle interactions while matching their counts by arity and retaining the singleton choices, or expose every interaction up to arity three. Fits are tested on fresh circular sequences and on a toroidal grid with the same named roles at different spatial offsets. The fitted coefficients travel with the named port contract. No target labels from those layouts fit or tune the readout.

| Target | Witnessed fit parameters | Median grid MSE with witnessed edges | Same-size shuffled edges | Dense through arity three |
| --- | ---: | ---: | ---: | ---: |
| Additive | 10 | < 1e-26 | < 1e-26 | 0.0018 |
| Two gates | 22 | < 1e-26 | 0.358 | 0.0054 |
| Pure three-way | 28 | < 1e-26 | 0.177 | 0.0050 |
| Overlapping interactions | 40 | < 1e-26 | 0.169 | 0.0042 |
| Pure four-way | 82 | < 1e-26 | 0.094 | 0.158 |
| Oscillatory pair | 10 | 0.161 | 0.287 | 0.496 |

The six analytic families each ran with six probe seeds. All 36 runs recovered the planted anchored edge sets. The first five target rules are in the declared dictionary, which makes their near-zero held-out errors an expressibility and wiring check. The oscillatory pair has the correct graph and remains hard to fit because the needed univariate functions are outside that dictionary. High validation error prompted an arity-four probe in every pure four-way run and every oscillatory run. Only the pure four-way case yielded a new edge. The design uses extra oracle responses for discovery, so equal fitting budgets do not establish an end-to-end sample-efficiency advantage.

The [factor transfer experiment](TENSOR_FACTOR_TRANSFER.md) follows up by learning oscillatory functions from measurements and reusing them in a different composition.

## What independently trained networks actually learned

We trained 18 generic two-hidden-layer neural networks, three per family, on random examples from the same six target rules. The probes access their outputs and use no model gradients or weights. They recovered 34 of 36 planted edge instances and found 47 additional witnessed edge instances. The pure three-way networks had a median target error of 0.00089 on ordinary samples and still exposed 14 additional edges across three seeds on the clamped inputs. The four-way target was harder to learn. Its planted edge was witnessed in one of three trained networks, with median target error of 0.062. These are interventions on the learned functions. A witness on an extra edge does not imply that training should have produced the teacher's exact factorization.

We also distill the frozen networks' responses into tensor-product readouts built from the witnessed edges or from additive terms on the same ports. On the pure three-way family, median grid MSE against the learned network fell from 0.168 to 0.00023. For two gates it fell from 0.342 to 0.00055. This is fidelity to a learned function. On the oscillatory task the surrogate also tracked the network closely, while the network itself had median error 0.276 against the original rule. A portable surrogate can faithfully preserve a model's errors.

## Reproduction

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python visuaml-client/voxel-replay/tools/evaluate_interaction_motif_discovery.py --write
python visuaml-client/voxel-replay/tools/evaluate_interaction_motif_discovery.py --reload
lean +leanprover/lean4:v4.35.0 visuaml-client/voxel-replay/proofs/InteractionContrast.lean
```

The [full receipt](../visuaml-client/voxel-replay/evidence/interaction-motif-discovery.json) includes probe counts, measured contrasts, chosen regularization, and fresh-layout errors. Query `INTERACTION_SIGNATURE` in the [motif index](MOTIF_INDEX.md) by source, named ports, or interaction order.
