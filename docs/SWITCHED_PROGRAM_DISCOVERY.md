# Reusing explanations of switching tensor programs

The previous [probe memory experiment](COMPOSITIONAL_PROBE_MEMORY.md) combined information from multiple observations of one operator. Here the system has to explain a program that changes how it updates a tensor as its internal phase advances. It can carry a verified explanation from one program to the next.

## What runs

Each program has a vector of integers modulo 17 and a phase that counts from 0 through 15 before wrapping. A condition on the phase bits selects one of two updates. An update can rotate the vector by one place, change its sign, or add a constant within the supplied catalogue. The search has 1,152 possible explanations. An explanation identifies the switch and both updates.

The cheapest probes read one tensor entry. Some start with a zero tensor to make the bias visible. Others start with a nonzero tensor to distinguish more updates. A full-vector read can identify the active update from a single phase. A trace samples all phases. The symbolic heuristic and transformer use the same hypotheses, observations, prices, and budget. Prices are explicit experimental cost units. Local CPU search time is measured separately. The prices vary with the probe and phase and are public to both policies.

The symbolic policy ranks probes by expected reduction in uncertainty per cost unit and weighs that against trying a certificate. The transformer uses causal attention over past actions and outcomes to score the same actions using the same per-action evidence statistics. Its training teacher can use the true answer on training systems to identify informative experiments. At evaluation the policy sees the posterior statistics and its observation history.

## What the library carries across runs

Every stored template comes from a source program that passed exact verification. It records the kind of switch and both updates, and leaves the phase bit positions open so the template can be reused after a change in wiring. Retrieval raises the scores of matching explanations. The whole hypothesis catalogue remains available when the template is wrong. The verifier checks the actual bit positions and the full vector update on every new program.

The fixed-library experiment evaluates fresh instrumentation and larger vector widths. Its first cohort uses source motifs with fresh bit placements. Its second cohort changes a guard family or branch update to produce combinations absent from the source library. Four out-of-grammar controls include a three-bit majority switch and per-entry bias. A separate chronological stream introduces three motifs absent from the source library. It compares freezing the source library with adding templates as soon as earlier episodes certify them. The stream is ordered to study repeated opportunities for reuse. It is separate from the primary held-out benchmark.

## Exact check and runtime replay

At each of the 16 phases, a fixed branch is affine in the vector. Two affine maps agree everywhere if they agree at zero and on the coordinate basis. The checker uses these points to compare the real tensor program with its proposed explanation. It returns a phase, input, and differing coordinate when it finds a discrepancy. Independent multi-step rollouts also compare every certified explanation with the running program across phase wraps.

The replay replaces one observed tensor value with an actual reading from an alternate program consistent with the earlier observations. It keeps the observation prefix and the policy’s prior context fixed. Both continuations run on the original program after the edit. The hypergraph records the inputs, the reading, the remaining candidates, and the next decision on both branches.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
python visuaml-client/voxel-replay/tools/evaluate_switched_programs.py --write
python visuaml-client/voxel-replay/tools/evaluate_switched_programs.py --reload
```

## First result and the check it motivated

The library reduced search costs when its templates carried over. In the fixed-library cohort, the symbolic policy certified all 24 familiar motifs at 64 units per episode with or without the library. Reuse cut total charged cost from 750 to 567 units. On the changed motifs, the same prior increased symbolic cost from 689 to 779 units. The transformer made 62 failed certificate attempts on those 24 changed cases with the fixed library, compared with 34 without it. This shows how prior experience can waste budget when it favors the wrong explanations.

| Chronological stream at 64 units per episode | Fixed library | Library updated after each certificate |
| --- | ---: | ---: |
| Symbolic coverage | 24/24 | 24/24 |
| Symbolic charged cost | 657 | 545 |
| Transformer coverage | 20/24 | 22/24 |
| Transformer charged cost | 1,078 | 880 |

The 36 source certifications cost 1,036 units to acquire. The table measures marginal reuse on later workloads and excludes that acquisition cost. The chronological stream updates the library from successful searches that the workload already required.

The follow-up holds the policy weights fixed and evaluates larger vectors, fresh bit placements, and new probe prices. A template prior is activated only when its surviving probability mass is at least twice what the surviving fraction of the full catalogue would predict. A separate certificate guard reserves enough budget for a certificate and makes ambiguous policies keep probing while a separating probe is affordable. The new cohort compares the fixed prior, the certificate guard on its own for the transformer, and the two changes together.

On the fresh changed-motif cohort at 64 units, the fixed-prior transformer certified 20 of 24 programs, spent 1,036 units, and made 47 failed certification attempts. Reserving the certificate budget and requiring further evidence when it was available raised coverage to 24 of 24, cut cost to 741, and removed all 47 failed attempts. The adaptive prior produced the same result at this budget. At 34 units, the fixed prior certified 10 of 24 and the guarded versions certified 21. The plain symbolic policy remained cheaper at the larger budget, using 709 units for 24 certificates. The stronger result here comes chiefly from how the system decides when to verify.

## Harvesting the same motif across neural circuits

A second runner presents the instrument with 18 executable PyTorch recurrent networks. It crosses three motifs with three implementations and two independently wired examples. The implementations use a direct readout, a permuted hidden representation, or a ReLU sign split with a pair of hidden units that cancel at the readout. Their integer inputs, signed unit weights, and small intermediates are represented exactly in float64. The register switches between two neural circuits. The construction guarantees affine updates on the integer state domain for each fixed phase. This is a controlled study of authored networks.

The search receives only runtime observations and verifier feedback. It recovers the same three motif templates across the different implementations and records six independently verified network sources per template. Both chooser types certified all 18 with and without the growing catalogue. The shared catalogue was updated from the certified symbolic run of each earlier network and was available in identical form to both choosers. It reduced symbolic cost from 546 to 511 units and transformer cost from 547 to 538 units.

The intervention checks a different kind of claim. Zeroing a hidden activation in the selected branch changes exactly the output entry predicted by its readout weights. Patching the inactive branch leaves the output unchanged. On all six sign-split networks, zeroing either of the duplicated activations causes equal and opposite changes, while zeroing both restores the original output. This is a reason to store verified observable behavior and circuit evidence together. Different circuits can implement the same rule, and an activation that looks important in isolation can be part of a cancelling pair.

```powershell
python visuaml-client/voxel-replay/tools/evaluate_network_motif_harvest.py --write
python visuaml-client/voxel-replay/tools/evaluate_network_motif_harvest.py --reload
```

[Switched-program traces and counterfactual](../visuaml-client/voxel-replay/evidence/switched-programs/results.json) · [Frozen policy](../visuaml-client/voxel-replay/evidence/switched-programs/policy.pt) · [Network catalogue and interventions](../visuaml-client/voxel-replay/evidence/network-motif-harvest.json)
