# Does recall survive the model's own continuation?

A cache edit can pass a direct recall test and then fail on the next turn. Two things can change during that gap. The edited state itself can evolve differently even if we feed the same tokens, and the edit can change the tokens that the model generates and feeds back. We tested both on a local Qwen3.5-0.8B Base checkpoint.

## Cross the cache and the continuation

Use the two previously saved donor-free notebook edits. Each case has a replacement notebook code, a separate archive code, and a country answer. Restore the clean and edited caches, and rebuild a third cache from corrected text. Continue each cache greedily from four cues. At each horizon, feed each generated sequence into every cache and separately probe all three exact answers. The zero-token horizon includes the cue itself. The uncued direct probe is recorded separately. All generated sequences are observed, with no exclusions based on whether the three answers pass.

The crossed cells compare the same tokens under different caches, or different tokens under the same cache. A forced sequence from another arm can be unlikely under the receiving cache. Those cells measure explicit counterfactuals, while the diagonal cells use each arm's own generated text. The four cues reuse two already selected edits, so the eight cue–subject combinations offer a controlled diagnostic rather than a population-level success estimate.

## Exact recall results

Both edits passed uncued immediate recall, including both protected answers. The old codes remained directly available in the clean cache. Rebuilding the corrected text produced no uncued joint pass on this run, with a narrow notebook miss in Switzerland and a tied first country token in Serbia.

With a cue and no generated tokens, the edited cache passed none of the eight joint checks. On the notebook cue itself the edited model generated the intended two-token code in both cases. After that generation, both caches reproduced the same notebook code when given the same continuation, regardless of which cache originally generated it. The archive probe then returned the new notebook code in place of the old archive code in both cases. This is direct evidence of an answer being echoed from the recent transcript while an older answer is displaced.

| Arm by source of eight generated tokens | Notebook exact | Archive exact | Country exact | All exact |
| --- | ---: | ---: | ---: | ---: |
| Clean cache, its own continuation | 0/8 | 8/8 | 8/8 | 0/8 |
| Edited cache, clean continuation | 0/8 | 8/8 | 8/8 | 0/8 |
| Clean cache, edited continuation | 2/8 | 6/8 | 7/8 | 0/8 |
| Edited cache, its own continuation | 2/8 | 6/8 | 7/8 | 0/8 |
| Edited cache, rebuilt continuation | 2/8 | 6/8 | 7/8 | 1/8 |
| Rebuilt cache, its own continuation | 6/8 | 7/8 | 5/8 | 5/8 |
| Rebuilt cache, edited continuation | 8/8 | 8/8 | 7/8 | 7/8 |

At eight tokens, the edit changed the emitted text on three of eight cue–subject combinations. At two tokens, it changed the text on two. The failure began before any generated feedback, and the crossed continuations then showed how feedback could make the replacement appear to survive while old recall failed. The rebuilt control was more resilient on these later probes, with failures of its own.

## Follow the change into the recurrent state

For one head, write its realized update as `S_next = A S + B`, where `A` depends on the retention gate, write strength and key, and `B` is the ordinary value write. Comparing a changed trace e with a reference c gives

```text
S_e,next - S_c,next = A_e (S_e - S_c) + (A_e - A_c) S_c + (B_e - B_c)
q_e S_e - q_c S_c   = q_c (S_e - S_c) + (q_e - q_c) S_e
```

This gives four signed contributions to the read difference. The first comes from the starting difference in recurrent state. Two come from changes to the transition and the write. The last comes from querying the changed state at a different address. The terms sum as vectors and can reinforce or cancel. The choice of reference assigns cross-terms, so component norms are neither percentages of the total nor separate causal interventions.

The paired reader compares two native descendants of the crossed run. First change the cache while holding the clean continuation fixed. Then change the continuation while holding the edited cache fixed. Trace five Qwen recurrent heads chosen in the earlier fast-weight study. For both comparisons record actual operands and states, evaluate the decomposition in float64, and verify that it agrees with independent recurrence replay. The replay also checks agreement with the native BF16 head output. Lean checks the corresponding scalar integer identities. The empirical read reconstruction applies to the recorded heads, before later layers and language-model logits.

Across 40 aligned comparisons per condition, independently replayed head reads agreed with the native BF16 output within 0.000432 maximum absolute error. The recurrent states started identical in both conditions. The cache edit touched attention records, and the continuation comparison starts twice from the same edited cache. The recurrent differences arose as those two interventions changed the operands that the heads subsequently received.

| Contrast at final notebook cue | Total RMS read difference | Transition | Drive | Query |
| --- | ---: | ---: | ---: | ---: |
| Edit cache, same clean continuation | 0.00947 | 0.00692 | 0.00638 | 0.00948 |
| Change continuation, same edited cache | 0.00413 | 0.01112 | 0.01112 | 0.00313 |

RMS pools the vector norms across the 40 head comparisons, with zeros included when the emitted sequences agreed. In the continuation contrast, the transition and drive terms partly canceled. Both were larger than the net read difference even after allowing for the query term. That is another case where individually large terms are insufficient to tell how much the combined read changes. The receipt indexes both contrasts for reuse.

## Reproduce

Run from the voxel replay directory with the VisuaML backend available on the Python path. Use the local checkpoint and the two versioned registry snapshots from the cache addressing experiment. Transformers used its stock Torch recurrence on the local GPU.

```powershell
$receipt = "evidence/local-x-portable-cache-address.json"
$sweep = "evidence/local-w-reversible-attention.json"
python tools/bench_qwen_generated_edit_guards.py $qwen $receipt $registry $sweep generated.json
python tools/bench_qwen_generated_delta_paths.py $qwen $receipt $registry generated.json paths.json
python -m unittest discover -s tools -p test_edit_composition.py
lean proofs/EditCompositionGuard.lean
```

[Generation and exact recall receipt](../../visuaml-client/voxel-replay/evidence/local-qwen-generated-edit-guards.json) · [Recurrent head and motif receipt](../../visuaml-client/voxel-replay/evidence/local-qwen-generated-delta-paths.json)