# Continual learning after the two-policy pilot

The original output-aware and factorized experiments both reproduced exactly from their pinned local checkpoints. The new experiments use those same GPT-2 and Qwen2.5-0.5B snapshots. Training, development and confirmation prompts are fixed in the committed protocols. The frozen weights and the policy edits are separate.

## Sequential enrollment and motif reuse

The benchmark enrolled each of the 100 policies in the same seeded order on both checkpoints. It audited every installed policy after every enrollment and retained all first-token decisions at the final stage. Each model saw 300 structured requests, 300 natural-language requests, and 597 protected prompts at the last stage.

| Checkpoint and selector | Correct structured answers | Correct natural answers | Correct routes | Protected activations | Old first tokens changed |
| --- | ---: | ---: | ---: | ---: | ---: |
| GPT-2, correct edit forced | 289/300 | 230/300 | — | — | — |
| GPT-2, motif reuse | 7/300 | 0/300 | 3/600 | 0/597 | 0/72 |
| GPT-2, fresh detector | 7/300 | 0/300 | 3/600 | 0/597 | 0/72 |
| GPT-2, lexical rule | 289/300 | 149/300 | 500/600 | 0/597 | 0/72 |
| Qwen, correct edit forced | 297/300 | 259/300 | — | — | — |
| Qwen, motif reuse | 115/300 | 103/300 | 56/600 | 430/597 | 4/72 |
| Qwen, fresh detector | 115/300 | 103/300 | 56/600 | 440/597 | 4/72 |
| Qwen, lexical rule | 297/300 | 165/300 | 500/600 | 0/597 | 0/72 |

The GPT-2 reuse and fresh arms agreed on every stage summary and every final route and token. On Qwen they gave the same final correct-answer counts, with ten fewer protected activations for reuse. This comparison provides no qualifying gain in enrollment efficiency. Neither arm ever reached the prespecified joint bar for correct natural-language coverage and retention. The irrelevant motif also failed. The lexical rule's coverage is bounded by its exact policy names and explicit action regex. It activated on two of the three natural-language instruction forms.

| Qwen with motif reuse | 2 policies | 5 policies | 10 policies | 25 policies | 100 policies |
| --- | ---: | ---: | ---: | ---: | ---: |
| Correct routes | 12/12 | 14/30 | 25/60 | 49/150 | 56/600 |
| Earlier-bank first tokens changed | 0/72 | 23/72 | 0/72 | 0/72 | 4/72 |

At 100 policies, Qwen applied edits to all 100 negations, all 100 hypotheticals, and all 100 descriptions in the fixtures. It applied an edit to 85 of 99 multi-intent prompts. Of Qwen's 218 correct first tokens at this stage, 164 came from the wrong policy. Distinct policies can agree on one category, so answer accuracy alone hid a routing error. The router also changed 212 of 600 first tokens relative to their initial enrollment-stage tokens. Those changes can include corrections as well as regressions. Old-task regressions and false activations are reported separately throughout the receipt.

Each model used 600 payload training prompts and 300 separate payload development prompts. Reuse and scratch consumed 48 training and 18 development action pairs from their respective domains. Reuse used existing source labels and zero new target action labels. Scratch used 48 target training pairs and 18 target development pairs. Those label counts are measured work budgets. Neither arm met the success criterion, so an empirical reuse ratio is undefined. The scale run made 105 backbone calls per checkpoint, including the reference and native-generation checks, and scored 3,325 cached full-vocabulary rows on GPT-2 and 7,267 on Qwen across the primary and calibration readouts. The additional generation audit is recorded separately. The first run took 72.47 seconds for GPT-2 and 275.99 seconds for Qwen on the local i7-10700KF CPU with four Torch threads. These are per-model elapsed times from a run that shared the machine with other work.

The comparison freezes a two-record action-motif view of the catalogue rather than testing every motif as a candidate. A simple rule beat both learned selectors on this named-policy fixture. Forced correctness and the separate composition experiment show that the modules can perform the learned computation. At scale, choosing a module and deciding whether the user requested its action are the unresolved parts. [Frozen protocol](CONTINUAL_ENROLLMENT_SCALE_PROTOCOL.md) · [All 100 enrollment stages and raw tokens](../visuaml-client/voxel-replay/evidence/local-continual-enrollment-scale.json)

### Isolating action from policy identity

This post-hoc ablation reuses the same fixture. It changes no thresholds. It replaces the learned policy ranking with a rule that admits exactly one literal enrolled name, then retains the learned action detector. The reported positive-prompt tokens come from the saved forced and clean runs. Protected prompts in this ablation are scored for activation only.

| Reused action detector | GPT-2 | Qwen2.5-0.5B |
| --- | ---: | ---: |
| Correct policy ranks with the action check bypassed | 6/600 | 56/600 |
| Correct routes with literal policy scope | 297/600 | 600/600 |
| Correct answers with literal policy scope | 287/600 | 556/600 |
| Protected activations with literal policy scope | 0/597 | 303/597 |

Policy ranking was the immediate failure in GPT-2. For Qwen, literal scope eliminates all wrong-policy choices on these positive prompts. Its action detector still accepts every negation, hypothetical and description, plus three quoted requests that name a policy. The scratch action detector gives 313 protected activations under the same constraint. Candidate grounding and action recognition therefore warrant independent evaluation even when answer generation is correct. [Ablation result](../visuaml-client/voxel-replay/evidence/local-continual-routing-scope-ablation.json)

## Serial composition and rank

Each workflow routes a ticket to a queue code, then translates that code into a dispatch code. The second edit receives the first stage's actual emitted token, using a new prompt that contains only that intermediate. Each edit was trained in isolation. A schedule supplied by the experiment calls the two modules in order.

| Checkpoint | No edits | First edit only | Second edit only | Both edits | Correct intermediate supplied |
| --- | ---: | ---: | ---: | ---: | ---: |
| GPT-2 | 0/12 | 0/12 | 0/12 | 12/12 | 12/12 |
| Qwen2.5-0.5B | 0/12 | 0/12 | 0/12 | 12/12 | 12/12 |

A composition counts only if both generated tokens are correct. The GPT-2 second-only control guessed four final answers and got zero intermediate codes right. It therefore had zero complete successes.

| Isolated stage | GPT-2 rank 1 / 2 / 3 | Qwen rank 1 / 2 / 3 |
| --- | ---: | ---: |
| Ticket to queue | 0 / 0 / 12 of 12 | 4 / 12 / 12 of 12 |
| Queue to dispatch | 0 / 0 / 12 of 12 | 8 / 9 / 12 of 12 |

The rank sweep truncates the fitted map and calibrates the gain for each rank on development. The results apply to that procedure and test set. They do not establish a lower bound on the rank of every possible edit. [Frozen protocol](CONTINUAL_EDIT_COMPOSITION_PROTOCOL.md) · [Native continuations](../visuaml-client/voxel-replay/evidence/local-continual-edit-composition.json)

## Routing when word order changes the task

Each “apply, not quote” prompt has a “quote, not apply” counterpart with the same token multiset, verified against both tokenizers. A feature that just sums token embeddings is mathematically invariant to that order. Ordered contextual states can represent the distinction, but the tested decision threshold still admitted quotes.

| Checkpoint | Depth picked on development | Correctly ranked pairs | Both decisions correct | Quotes accepted |
| --- | ---: | ---: | ---: | ---: |
| GPT-2 | 3 | 12/12 | 1/12 | 10/12 |
| Qwen2.5-0.5B | 1 | 9/12 | 4/12 | 5/12 |

There are three development pairs per depth, so selecting a depth gives a small diagnostic. The confirmation results distinguish the ability to rank two alternatives from the ability to choose a safe cutoff on individually presented requests. [Frozen protocol](CONTINUAL_ROUTING_WORD_ORDER_PROTOCOL.md) · [Full depth sweep](../visuaml-client/voxel-replay/evidence/local-continual-routing-word-order.json)

## Machine-checked preservation

The edit-stack proof states that an inactive suffix preserves the entire previous computation under the same deterministic downstream function. It also checks a counterexample to arbitrary reordering of two active state transformations. The preservation proof assumes the new routes abstain. The test suites measure whether abstention actually occurs. A statistical bound on future false activations would also need an input distribution and an appropriate sampling assumption. The fixture shares templates across policies, so the protected-row count does not by itself establish that coverage. [Lean theorem](../visuaml-client/voxel-replay/proofs/ContinualEditStack.lean)

## Reproduce locally

Run from the repository root with both pinned checkpoint snapshots already cached. The scale runner compares a cached full-vocabulary readout with ordinary three-token native generation on a subset before scoring the full bank.

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
python visuaml-client/voxel-replay/tools/evaluate_local_output_aware_continual.py --reload
python visuaml-client/voxel-replay/tools/evaluate_local_factorized_continual.py --reload
python visuaml-client/voxel-replay/tools/evaluate_local_continual_enrollment_scale.py --reload
python visuaml-client/voxel-replay/tools/evaluate_local_continual_routing_scope.py --reload
python visuaml-client/voxel-replay/tools/evaluate_local_continual_edit_composition.py --reload
python visuaml-client/voxel-replay/tools/evaluate_local_continual_routing_word_order.py --reload
lean +leanprover/lean4:v4.35.0 visuaml-client/voxel-replay/proofs/ContinualEditStack.lean
```

The local comparison uses shared payloads, a scratch detector, an unrelated motif, and a lexical selector. GRACE and WISE offer separate published comparison points for future experiments with implementations and matched data. [GRACE](https://arxiv.org/abs/2211.11031) · [WISE](https://proceedings.neurips.cc/paper_files/paper/2024/hash/60960ad78868fce5c165295fbd895060-Abstract-Conference.html)
