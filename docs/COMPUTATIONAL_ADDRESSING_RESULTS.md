# Computational addressing, abstention, and typed workflows

This phase separates identifying the requested policy, recognizing whether the user asked to run it, checking the case fields, and executing the edit. It uses the pinned GPT-2 and Qwen2.5-0.5B checkpoints already cached on this machine.

## Confirmation design

The pilot paired each reference style with one action sentence. Its oracle-isolated measurements are interpretable, but integrated differences could come from either field. The primary confirmation uses fresh action wording and fully crosses all three command forms with canonical, registered-alias, and descriptive references within each policy. All detector fits, development-set thresholds, and payload training stay fixed. Each model sees 162 active, genuine requests per bank, over two independently seeded 18-policy banks. The three policies in each region have pairwise disjoint expected codes for each category. [Frozen protocol](COMPUTATIONAL_ADDRESSING_PROTOCOL.md) · [Pilot receipt](../visuaml-client/voxel-replay/evidence/local-computational-addressing.json) · [Crossed confirmation](../visuaml-client/voxel-replay/evidence/local-computational-addressing-crossed.json)

## Oracle-isolated decisions and native execution

These totals combine both 18-policy banks. The two checkpoints see the same 324 genuine requests and 584 protected rows per model. Each protected total includes the earlier 72-task audit and 16 ordinary prompts for each bank. Those reference prompts repeat across banks.

| Check | GPT-2 | Qwen2.5-0.5B |
| --- | ---: | ---: |
| Correct identity with action supplied, published names and aliases | 216/324 | 216/324 |
| Correct identity with action supplied, cosine retrieval | 268/324 | 244/324 |
| Descriptive references correctly resolved by cosine | 63/108 | 66/108 |
| Genuine actions accepted with identity and applicability supplied | 108/324 | 216/324 |
| Protected actions accepted with identity and applicability supplied | 0/324 | 108/324 |
| Explicit applicability checks correct on known cases | 720/720 | 720/720 |
| Correct native answers with the right edit forced | 172/324 | 259/324 |
| Correct native answers with a same-region disagreeing edit forced | 42/324 | 0/324 |

The action row uses the most conservative threshold calibrated on development. Qwen accepted 54 comparisons and 54 negations. At the most lenient predeclared cutoff it accepted all genuine requests and still accepted these 108 protected cases. GPT-2's four cutoffs made the same confirmation decisions. Reusing the first bank's action detector produced the same decisions as fitting locally. Both banks use the same training and development headers, which limits the inference about transfer.

A same-region wrong policy is assigned a different correct code for every case. GPT-2's actual wrong-policy edits sometimes still emitted the expected code. That result is an intervention error that can conceal a procedural failure even on a codebook designed to disagree. The forced and untouched native outputs, selected module IDs, and exact token IDs are all saved.

| Integrated selector | GPT-2 right routes / answers / protected activations | Qwen right routes / answers / protected activations |
| --- | ---: | ---: |
| Lexical action and published names | 72 / 25 / 0 | 72 / 52 / 0 |
| Learned action and unconstrained ridge identity | 72 / 29 / 12 | 121 / 98 / 120 |
| Learned action, published names, and scoped fallback | 80 / 30 / 0 | 154 / 126 / 82 |
| Reused action, published names, and scoped fallback | 80 / 30 / 0 | 154 / 126 / 82 |

The hybrid resolves registered identities first and uses region-constrained ridge only for unresolved names. Its applicability guard requires one active status and one category. All integrated arms preserved the old and ordinary prompts on this fixture. Those prompts lack the required fields. The oracle-action retrieval numbers also show what a more accurate fallback could recover, since the integrated experiment uses a conservative margin on the ridge fallback.

## Spectral capacity

Each layer's centered training prototypes yield a Gram spectrum, entropy effective rank, mutual coherence, and within-policy and between-policy covariance traces. The receipt records the confirmed true-class margins for each prefix length. The development selector chose the token bag for addressing in both banks on both models. The action selector instead chose a contextual state at the end of the instruction line.

| Forecast of cosine routing accuracy on the second bank | GPT-2 MAE | Qwen MAE |
| --- | ---: | ---: |
| Enrollment count | 23.92 pp | 25.17 pp |
| Enrollment count and spectral features | 21.51 pp | 19.49 pp |
| Enrollment count and representation port | 7.67 pp | 4.65 pp |
| Enrollment count, port, and spectral features | 7.46 pp | 5.48 pp |

The first two rows were fixed in the original protocol. The last two are a post-hoc check using one indicator per representation port, with the same ridge penalty. Spectral features help against enrollment count alone, but add little for GPT-2 and worsen Qwen's error once representation port is included. The two-bank experiment does not establish representational crowding as the cause of routing degradation.

## Typed workflow planning

The previous supplied-schedule result reproduced exactly. The new experiment trains a third independent edit, from dispatch labels to service seals. The typed planner searches the module graph from the requested input type to the requested output type. It automatically orders the edits in a unique compatible chain. Every step passes its actual generated token to the next step only after checking the token's declared type.

| Outcome | GPT-2 | Qwen2.5-0.5B |
| --- | ---: | ---: |
| Typed planner, correct at every native step | 18/18 | 18/18 |
| Three-step subset, correct at every native step | 6/6 | 6/6 |
| Learned text-to-type selector, correct reachable schedules | 0/6 | 3/6 |
| Learned selector, exact endpoint pair including unreachable prompts | 0/10 | 5/10 |

The typed plans matched the supplied schedules. The catalogue containing only the new module and the empty catalogue could not plan from a ticket to a seal. The full catalogue admitted the two new multi-step combinations. A duplicate path caused an ambiguity rejection. A reversed chain failed its interface checks. Injecting an incompatible intermediate stopped all three executions before the second module. A separate check joined the saved queue-to-seal continuations to the other valid queue tokens from each three-step case. These substitutions satisfy the interface and change all six final values per checkpoint. Type compatibility and intermediate value correctness are distinct requirements. The learned selector reused the same planner with its inferred types, so its errors isolate goal binding in this test. An empty schedule on an unreachable request can be correct by coincidence even when the types were inferred incorrectly. [Frozen protocol](CONTINUAL_TYPED_WORKFLOW_PROTOCOL.md) · [Native token and planning traces](../visuaml-client/voxel-replay/evidence/local-continual-typed-workflow.json)

## Reproduce locally

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
python visuaml-client/voxel-replay/tools/evaluate_local_continual_edit_composition.py --reload
python visuaml-client/voxel-replay/tools/evaluate_local_computational_addressing.py --reload
python visuaml-client/voxel-replay/tools/evaluate_local_computational_addressing.py --crossed --reload
python visuaml-client/voxel-replay/tools/evaluate_local_continual_typed_workflow.py --reload
python visuaml-client/voxel-replay/tools/audit_local_computational_addressing.py
```

The planner tests automatic scheduling given typed goals. Goal discovery from open-ended requests, transfer to unrelated task families, and an acquisition-cost comparison against the full catalogue remain separate experiments.
