# Semantic compilation, intervention failures, and verified repair

## New semantic fixture

The new fixture scores 216 requests per checkpoint, including 54 genuine executions and 162 protected instructions. The models share an exact literal registry for policy and category. Ground truth specifies the full scope tree. The strict symbolic parser has a declared grammar for the supported surface forms. Its coverage on unfamiliar language is measured separately from its coverage inside that grammar.

| Method at the strict setting | GPT-2 exact tree | GPT-2 genuine / protected allowed | Qwen exact tree | Qwen genuine / protected allowed |
| --- | ---: | ---: | ---: | ---: |
| Scope grammar | 90/216 | 36 / 0 | 90/216 | 36 / 0 |
| Linear action probe | — | 54 / 12 | — | 54 / 3 |
| Linear tree decoder | 102/216 | 32 / 4 | 60/216 | 35 / 4 |
| Nonlinear tree decoder | 97/216 | 54 / 8 | 88/216 | 53 / 5 |
| Symbolic and neural agreement | 90/216 | 36 / 0 | 90/216 | 36 / 0 |

The nonlinear readout detected more genuine requests than the strict grammar and still activated on some protected inputs. Requiring agreement restored the grammar's operating point in this fixture. It did not extend safe coverage. None of the three tested thresholds for a learned arm matched or exceeded 36 genuine authorizations with zero protected authorizations on both checkpoints. The receipt preserves authorization for every request, full parsed trees, nesting depths, and the full development-calibrated risk–coverage points. Earlier task and ordinary prompts did not supply a valid binding in the common registry, so they cannot invoke a new edit under these rules. [Frozen protocol](SEMANTIC_COMPILATION_PROTOCOL.md) · [Raw trees and authorization decisions](../visuaml-client/voxel-replay/evidence/local-semantic-compilation.json)

A post-hoc native check applied the selected edits to every protected row falsely authorized at the strict operating point. Every such mistake changed the first generated token for its arm. The nonlinear tree changed 8 protected first tokens on GPT-2 and 5 on Qwen. The strict grammar and agreement arms authorized zero protected edits. [Native protected-input effects](../visuaml-client/voxel-replay/evidence/local-semantic-protected-effects.json)

## Forced edits on the new fixture

The intended edit was forced independently of every parser. GPT-2 emitted 52 correct answers out of 54. In the two failures, the learned signal ranked the right code first and competition among the native code logits still defeated it. Both were recovered when the fixed gain was doubled. Qwen was correct on all 54. These simpler request frames are a different evaluation distribution from the archived crossed banks.

The one-token codebook-prompt arm scored zero on this output format for both checkpoints. The direct symbolic table produced all expected labels. These are one prompt form and one exact symbolic reference, with no broad claim about retrieval prompting. The output-only control restricts the same learned increments to the three code logits. The late hidden-state edit passes through an affine head, so any change from that control concerns off-target vocabulary scores at this port. Earlier interventions and downstream nonlinear effects are outside this localization experiment.

## Diagnosis of the archived crossed-bank failures

The original confirmation is unchanged. I recreated its payloads from the same training examples, reproduced **all 217 forced failures**, and also reproduced the first six successes from each bank. The controls below are evaluated on the known historical failures. They provide causal tests on those rows and do not estimate how deploying a modified edit would affect the full bank.

| Check on historical failures | GPT-2 | Qwen2.5-0.5B |
| --- | ---: | ---: |
| Forced failures reproduced | 152 | 65 |
| Learned edit preferred the wrong code | 60 | 18 |
| Right code lost even among the three registered codes | 97 | 27 |
| Right code led the codebook and lost to another vocabulary token | 55 | 38 |
| Recovered at four times the original gain | 83 | 48 |
| Recovered with the learned increment confined to code logits | 55 | 0 |
| Recovered by supplying the correct one-hot code signal | 152 | 65 |

The top learned preference and the final logit races measure different things, so the wrong-preference row can overlap with either type of logit race. GPT-2 benefited in some cases from preventing the intervention from moving other vocabulary logits. The same control rescued no Qwen misses, despite its frequent outside-codebook competitors. Stronger gain recovered failures on both. The one-hot control fixes the choice and changes the confidence of the injected signal. Its result demonstrates that the output port can emit the target under this intervention. It does not establish that every failure originated in argument extraction. [Immutable source and per-row perturbations](../visuaml-client/voxel-replay/evidence/local-crossed-edit-diagnosis.json)

## Refinement and selective repair

I replayed native token transitions from the pinned two-prompt-form, three-step workflow. The postcondition compares the actual output with the declared map for the current input, so a well-typed wrong value can fail immediately. The injected faults include wrong values, incompatible tokens, multiple failures, and a persistent perturbation. Both checkpoints produced the same aggregate results.

| Runtime | Correct of 54 | Wrong outputs returned | Logical native calls |
| --- | ---: | ---: | ---: |
| Type membership alone | 6 | 24 | 144 |
| Refinement check and stop | 6 | 0 | 108 |
| Bounded full restart | 48 | 0 | 276 |
| Local retry with declared fallback | 54 | 0 | 216 |

For the 42 transient fault cases, both repair strategies completed every workflow. Local retry used 174 logical native steps and full restart used 222. The remaining six persistent cases required the trusted fallback. Local retry identified the first corrupted step in all 48 injected-fault cases per checkpoint. These are counts over a replay, with no inference-latency estimate. Lean checks that any accepted candidate, including a repair, satisfies the supplied Boolean postcondition. The theorem assumes the supplied postcondition expresses the intended relation. [Protocol](REFINEMENT_REPAIR_PROTOCOL.md) · [Raw fault and repair traces](../visuaml-client/voxel-replay/evidence/local-refinement-repair.json) · [Lean proof](../visuaml-client/voxel-replay/proofs/RefinedMotifExecution.lean)

## Controlled spectral alignment

In a generated Gaussian nearest-prototype model, I held the class prototypes and both the Gram and covariance eigenvalues fixed. Only the alignment of high-variance noise with class differences changed. At 18 policies, accuracy changed from 94.01% with low noise along class differences to 29.96% with high noise along them. The corresponding predictions were 93.99% and 29.50%. A joint signed rotation preserved every score exactly. All four enrollment sizes agreed with the analytical prediction within one percentage point. This is a causal control within the synthetic generator. It does not establish a noise model for GPT-2 or Qwen. [Protocol and prediction](ROUTING_ALIGNMENT_PROTOCOL.md) · [Raw measurements](../visuaml-client/voxel-replay/evidence/local-routing-alignment.json)

## Reproduce locally

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
python visuaml-client/voxel-replay/tools/evaluate_local_semantic_compilation.py --reload
python visuaml-client/voxel-replay/tools/evaluate_local_semantic_protected_effects.py --reload
python visuaml-client/voxel-replay/tools/evaluate_local_crossed_edit_diagnosis.py --reload
python visuaml-client/voxel-replay/tools/evaluate_local_refinement_repair.py --reload
python visuaml-client/voxel-replay/tools/evaluate_routing_alignment.py --reload
lean +leanprover/lean4:v4.35.0 visuaml-client/voxel-replay/proofs/RefinedMotifExecution.lean
```
