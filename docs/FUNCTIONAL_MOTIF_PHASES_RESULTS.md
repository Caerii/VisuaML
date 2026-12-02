# Functional geometry and recoverable motifs

This round tests each phase on local checkpoints or independently generated fixtures. The source crossed confirmation and motif receipts remain frozen at their recorded commits.

## A — Direction, strength, and intervention layer

All 217 historical forced failures were re-created with their original native first tokens. For each direction, the final head writes every vocabulary score as intercept plus gain times slope. The target must satisfy a linear inequality against every competitor. Intersecting those inequalities gives its complete weak-winning interval for nonnegative gain, including any upper cutoff. The receipt separately records native FP32 winners and competitors at seven gains.

| Archived failure control | GPT-2 | Qwen2.5-0.5B |
| --- | ---: | ---: |
| Re-created failures | 152 | 65 |
| Original direction has no winning interval | 57 | 17 |
| Original direction recovered at 4× gain | 83 | 48 |
| Relabeling recovered at the original gain | 34 | 4 |
| Relabeling admits a winning interval at some gain | 152 | 65 |
| Original direction has a finite winning interval | 3 | 1 |

Relabeling swaps the largest of three learned code coefficients with the coefficient at the intended code. It uses the declared category and policy mapping, holds the coefficient norm fixed, and leaves the original gain knob unchanged. The lift to the residual stream can change the residual norm, which is recorded per row. Thus the result is an oracle code-binding intervention at a controlled coefficient strength. It does not infer ambiguous arguments.

On 18 new active prompts per checkpoint, the original gain at the final head produced 16 correct answers for GPT-2 and 13 for Qwen. The same residual displacement before the last block produced 0 and 16. Across the fresh active and protected rows, the earlier intervention changed slopes even on adjacent gain segments where the identity of the strongest competitor stayed fixed. This is a port-sensitivity test with an unchanged displacement. No new edit was optimized for the earlier port. [Protocol](FUNCTIONAL_GEOMETRY_PROTOCOL.md) · [Response curves and affine intervals](../visuaml-client/voxel-replay/evidence/local-functional-geometry.json)

## B — Functional geometry

A real-activation routing readout was fitted on separate policy examples. The test applies signed perturbations of norm 0.16 to 18 held-out normalized activations per checkpoint. One direction comes from the known target and clean rival weights. The other is perpendicular to the entire fitted readout. The two signed perturbation pairs have the same rank-one second-moment spectrum.

| Real-activation routing control | GPT-2 | Qwen2.5-0.5B |
| --- | ---: | ---: |
| Untouched | 10/18 | 3/18 |
| Direction opposing the target margin | 0/18 | 3/18 |
| Direction supporting the target margin | 18/18 | 9/18 |
| Readout-null directions, either sign | 10/18 | 3/18 |

The stored directional score changes agree with the fitted readout calculation. Clean scores alone are identical before all these perturbations. The result concerns a fixed decoder on real activations with the known target used to choose a direction. The receipt records principal angles between the policy signal, within-policy variation, router, intervention span, code readout, and a small protected-output foil basis. Those angles are descriptive. The causal test directly manipulates orientation.

The Gaussian replication crossed 36 combinations of seeds, widths, class counts and priors. Both covariance orientations shared their eigenvalues within each comparison. The multiclass formula predicted every measured accuracy to within **0.70 percentage points**. [Synthetic replication](../visuaml-client/voxel-replay/evidence/local-alignment-replication.json)

## C — Structured execution scope

The learned decoders use the existing source fixtures and thresholds calibrated on source development. The new test scores 54 genuine requests and 162 protected requests per checkpoint. Binding uses the same literal names and category registry in all arms. At the strict operating point:

| Parser | Genuine authorized, GPT-2 / Qwen | Protected authorized, GPT-2 / Qwen | Exact trees, GPT-2 / Qwen |
| --- | ---: | ---: | ---: |
| Scoped grammar | 36 / 36 | 0 / 0 | 90 / 90 |
| Lexical parser | 36 / 36 | 0 / 0 | 36 / 36 |
| Linear tree decoder | 27 / 42 | 19 / 17 | 51 / 47 |
| Nonlinear tree decoder | 54 / 54 | 58 / 44 | 61 / 63 |
| Agreement with scoped grammar | 36 / 36 | 0 / 0 | 90 / 90 |

The tree grammar recovered additional protected interpretations inside its declared syntax. It did not extend genuine coverage over lexical authorization here. Every nonlinear false authorization changed the protected prompt's native first token in the intervention check. The learned proposals and their exact trees remain in the receipt, along with the other operating points.

## D — A verifier independent of the proposer

The new task is to find a subset of 12 integer weights per branch with a required sum. The proposer uses trained mask logits, the fallback uses reachable-sum search, and the independent final verifier recomputes the mixed-radix target from the original groups and returned witness. The 72 workflows cross three branch counts with clean, correlated, persistent, and inconsistent-goal cases.

| Method | Correct returns | Wrong returns | Abstentions | Search expansions |
| --- | ---: | ---: | ---: | ---: |
| Exact search | 54 | 0 | 18 | 81,436 |
| Symbolic proposal with search fallback | 54 | 0 | 18 | 69,292 |
| Neural proposal with local repair | 54 | 0 | 18 | 81,436 |
| Neural proposal with full restart | 54 | 0 | 18 | 81,436 |
| Incomplete acceptance control | 0 | 72 | 0 | 0 |

The sound arms stop on all 18 stale local goals when checked against the original target. The neural arms made 576 proposal attempts each and reduced no search on this workflow sample. The traced CPU measurements separate training and batch inference from verification and search over cached proposal scores. They do not measure an online neural retry. They are single local observations, and Python allocation peaks exclude native tensor memory. This fixture provides a direct symbolic baseline and no practical neural speedup. [Protocol](VERIFIED_PROPOSAL_PROTOCOL.md) · [Verified workflows](../visuaml-client/voxel-replay/evidence/local-verified-proposals.json) · [Timing and allocation observations](../visuaml-client/voxel-replay/evidence/local-verified-proposals-profile.json)

## E — Dependency depth and bounded repair

The cached sum-tree experiment checked depths 2, 4 and 6. At depth 6 a full recomputation updated all 127 nodes. Local repair updated 7 nodes after a leaf fault, 8 after two faults whose changes cancel in the aggregate, and 6 after an internal fault. The auditor still read all 127 certificates. A 14-node recomputation budget admitted every local repair at that depth and prevented full restart. Cancellation passes an aggregate-only check and fails the constituent checks. The Lean result establishes that an accepted trace satisfies its declared step relations given sound validators. It also proves reuse of a certificate with an unchanged input. Neither theorem assumes a successful retry exists. [Dependency and budget traces](../visuaml-client/voxel-replay/evidence/local-certificate-dependency-repair.json) · [Lean](../visuaml-client/voxel-replay/proofs/ComposableMotifCertificates.lean)

## F — Matched training and frozen catalogue transfer

Across three seeds, each architecture had 12,906 parameters and 320 equal-size updates, with the same forward linear product count. On 1,152 held-out branch proposals, the dense model produced 12 valid witnesses, the scoped one 25, and the irrelevant-scope control 3. Dense and scoped models both authorized all 123 genuine held-out cases and zero protected cases in this generated task. Changing the sibling input affected every dense case and no scoped case by construction. This small explicit-symbol scope task is separate from natural-language authorization.

A second two-seed experiment selected the scoped prior through an adapter tied to four frozen typed-workflow and repair records. At 192, 768 and 1,536 unique training rows, retrieval produced 5, 12 and 13 valid proposals out of 768 each. Empty catalogue produced 3, 5 and 7, and irrelevant scope produced 2, 0 and 0. No arm met the declared acquisition threshold. The tests preserve a modest validity difference and provide no measured budget-to-criterion advantage. [Budget and source-selection evidence](../visuaml-client/voxel-replay/evidence/local-catalogue-acquisition.json)

## Reproduce locally

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
python visuaml-client/voxel-replay/tools/evaluate_local_functional_geometry.py --reload
python visuaml-client/voxel-replay/tools/evaluate_alignment_replication.py --reload
python visuaml-client/voxel-replay/tools/evaluate_verified_proposals.py --reload
python visuaml-client/voxel-replay/tools/evaluate_certificate_dependency_repair.py --reload
python visuaml-client/voxel-replay/tools/evaluate_catalogue_acquisition.py --reload
python visuaml-client/voxel-replay/tools/audit_functional_motif_phases.py
lean +leanprover/lean4:v4.35.0 visuaml-client/voxel-replay/proofs/ComposableMotifCertificates.lean
```
