# Factoring a multiplicative attention rule

Two branches can combine by adding their outputs or by multiplying them. These mechanisms can give similarly small errors on some inputs. This study adds a three-branch sum and a two-branch product to the motif search and checks whether their inferred rules hold on new input shapes and across six steps of a rollout. It starts with the six systems that defeated the previous two-branch additive search. [Previous grammar expansion](MOTIF_GRAMMAR_EXPANSION.md)

## Recovering the rule

Each branch computes a message from the current array. The additive candidate combines three messages and their products with the current state, along with one shared state term. The product candidate multiplies two messages and gates the result by a quadratic in the current state. Each model has a linear least-squares fit once its branch identities are known.

The primary screen scores all 6,216 message pairs for products. It also scores the three-branch sums formed by extending the 24 best additive pairs, using the small Gram matrix of their feature columns. The eight most promising candidates across both families can proceed to clean verification. If these fail, four more fits are available using observations from a different probe panel. A final four-fit allowance can use the complete screen of three-branch sums on the first panel. These decisions depend on observed scores and validation. Every accepted candidate passes independent larger-shape and six-step replay checks. Noise of up to 0.015 per scalar is added to the probe outputs in one condition. The complete fit and validation use separate clean observations.

## What the product can tell us about its factors

Suppose the first gate is `a + b x` and the second is `c + d x`. When they share the same input, the observed quadratic is

`ac + (ad + bc)x + bd x²`.

Its discriminant is `(ad − bc)²`. A genuine negative discriminant rules out this pair of real affine factors. For a nonzero polynomial with real affine factors, shared-input observations recover them up to swapping and reciprocal scaling. Multiply one by any nonzero number and divide the other by that number, and the product stays the same.

Giving the gates independent inputs `u` and `v` changes what we can see. The difference between the two assignments is `(bc − ad)(u − v)`, multiplied by the fixed message product. This makes a targeted test possible. Keep both messages fixed, choose different gate inputs at a coordinate with a large message product, and compare the two predicted outputs. If the predictions are separated by more than twice the measurement error bound, the observation picks out one assignment. Proportional factors give exactly the same output even with independent inputs. Reciprocal scaling remains invisible. Lean checks the polynomial identities and the separation argument over integers. [Lean proof](../visuaml-client/voxel-replay/proofs/CoupledGateIdentifiability.lean)

This second experiment uses access to the individual gate inputs. Ordinary observations of the complete update are sufficient to fit its quadratic, and they leave the gate assignment ambiguous.

## Local results

The table reports exact branch recovery for 42 systems. Every accepted fit passed a separate shape test and six-step replay.

| System | Clean probe | Noise bounded by 0.015 |
| --- | ---: | ---: |
| Previously missed additive triples | 3/3 | 3/3 |
| Previously missed multiplicative pairs | 3/3 | 3/3 |
| Fresh additive triples | 10/10 | 10/10 |
| Fresh multiplicative pairs | 12/12 | 12/12 |
| Proportional and near-proportional factors | 6/6 | 6/6 |
| Irreducible quadratic gates | 4/4 | 4/4 |
| Cubic controls accepted by the search | 0/4 | 0/4 |

Under probe noise, the primary screen recovered 36 of the 38 representable systems. An alternate probe recovered one missed product after 11 total fits. One additive triple needed the complete triple screen and 13 total fits. The primary screen considered a median of 2,546 triples out of 227,920. The four cubic controls each exhausted the 16-fit allowance without an accepted model. The largest replay difference among accepted fits was below 2.7e-15. An independent numerical check matched 30 block scores to direct least squares and reconstructed 120 generated affine products, including repeated factors.

The 15 ordinary factorable products all produced a gate-assignment probe with a separation greater than 0.03, twice the specified measurement radius. The selected assignment matched an independent pair of gate inputs in every case. The three proportional controls tied. The three near-proportional controls had candidate separations between 0.00118 and 0.00220, too small for a guarantee at that noise level. Two assignments matched the withheld intervention and one failed. All four negative-discriminant systems passed replay as polynomial gates and were correctly excluded from the real-affine-factor class.

This gives VisuaML two kinds of evidence for a recovered rule. Ordinary inputs can certify its behavior on the chosen shape and rollout checks. A probe at an internal gate can establish which branch receives which factor, when the measurement has enough separation. The fixture uses synthetic attention motifs with accessible internal ports.

## Reproduce locally

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python visuaml-client/voxel-replay/tools/evaluate_coupled_motif_grammar.py --reload
lean +leanprover/lean4:v4.35.0 visuaml-client/voxel-replay/proofs/CoupledGateIdentifiability.lean
```

[Raw trials, gate assignments, and replay errors](../visuaml-client/voxel-replay/evidence/motif-coupled-grammar.json)

[The gate learning experiment](MULTIPLICATIVE_GATE_LEARNING.md) tests how shared versus independent gate inputs change subsequent adaptation on the recovered factorable graphs.
