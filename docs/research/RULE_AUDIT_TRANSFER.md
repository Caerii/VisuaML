# Can old compiler mistakes predict which checks to run on new rules?

Previously, a model compiled “dispatch is sufficient, otherwise both other records must match” into a dispatch check alone. The result passed four simple examples and still gave a wrong decision. This experiment tests whether the rows where earlier programs failed can help find counterexamples to fresh programs sooner.

## Frozen prior and held-out collection

The prior comes from the [written-rule compiler experiment](COMPILED_WRITTEN_RULES.md). We independently typecheck the recorded programs, verify their bindings, and compare each program's eight decisions with the annotated decisions. An error pattern is an eight-bit mask whose set bits identify disagreements. We freeze one empirical prior per model and prompt style, with uniform smoothing equivalent to one additional candidate.

We authored 24 new policies using six different truth functions, two scenarios, two phrasings per function, and a separate code vocabulary. Neither letter polarity of any fresh truth table occurs in the training receipts. Each model authored every policy with and without an example. The new run produced 96 candidates across the same two local models, Qwen3-4B Instruct 2507 Q4_K_S and Empero Qwen3.8-9B Distill Q4_K_M. The audit never uses a fresh decision label until it queries that row. Invalid expressions and mismatched literal bindings are rejected before the budgeted audit.

## Planning the checks

For a fixed rule proposal, each label either exposes an error and stops the audit or agrees and leaves one possible continuation. Thus an order is sufficient to describe the check policy. For a set C of already checked rows, the remaining hypothesis weight is the sum of weights of error masks disjoint from C. The next row removes precisely those remaining masks with an error at that row. The planner uses subset sums to compute these weights and an exact search over checked-row sets to minimize missed error weight at a given budget. It breaks ties by expected labels spent before rejection.

The learned orders use past errors from the same model, the other model, or both, with the prompt style held fixed. The program-derived comparator uses input omissions, reversals, and swaps of the current proposed truth table without looking at historical errors. The fixed comparators begin with all records matching or with zero and one matches. The uniform comparator is the exact expectation over randomized orders. After the primary run, we also compared ranking rows by their individual historical coverage and greedy planning that discounts errors already covered. Those two diagnostics use the same frozen pooled prior.

## Prospective results

Of 96 authored candidates, 78 passed the type and binding checks. Of those, 46 had at least one wrong decision. Each table cell reports wrong programs detected and total decision labels spent across the 78 eligible programs. Every method stops spending on a candidate at its first disagreement.

| Plan | At most 1 label | At most 2 | At most 4 | At most 8 |
| --- | ---: | ---: | ---: | ---: |
| All-match-first fixed | 24 / 78 | 36 / 132 | 38 / 214 | 46 / 359 |
| Zero-and-single-match fixed | 21 / 78 | 31 / 135 | 38 / 228 | 46 / 373 |
| Uniform random, expected | 19.88 / 78 | 29.07 / 136.12 | 38.63 / 228.21 | 46 / 372.42 |
| Program-derived counterfactuals | 18 / 78 | 26 / 138 | 33 / 239 | 46 / 387 |
| Learned from the same model | 20 / 78 | 33 / 136 | 39 / 220 | 46 / 360 |
| Learned from the other model | 16 / 78 | 35 / 140 | 42 / 219 | 46 / 356 |
| Learned from both models | 25 / 78 | 32 / 131 | **43 / 216** | **46 / 352** |

All 46 wrong fresh programs had an error pattern absent from both prompt-matched training sets. At four checks, pooling still found more wrong programs than either fixed order. The largest gain was for 9B programs authored with an example. The pooled plan caught 21/21 at 43 labels, compared with 17/21 at 47 labels for the all-match-first order. With two checks the same fixed order beat pooling overall. The gains are concentrated in this small synthetic experiment.

At four checks, ranking individual rows by pooled coverage caught 36 wrong programs. Accounting for overlapping coverage caught 43. Greedy ordering and the exact planner tied on all four evaluated budgets. This suggests that spreading checks across failure modes mattered here. The experiment found no incremental gain from exact search over the greedy rule.

## Guarantee and scope

Learning the order can save labels during a complete audit because wrong candidates stop early. It cannot make an incomplete audit certify an unrestricted Boolean rule. Lean proves that any unqueried row can conceal a disagreement consistent with every label already seen. It also proves that covering every row is sufficient. A Python test constructs and parses all 256 truth functions within the actual bounded rule language, so the alternative functions in the counterexample are available to this compiler.

The simulator charges one unit per independently supplied decision label. It does not estimate human annotation time or compare end-to-end latency against answering a policy directly. The six held-out rule functions and two local checkpoints establish a prospective transfer test, with related observations across scenarios and prompt styles. Deployment should use the complete audit for exact acceptance unless a smaller, independently justified rule family excludes the untested alternatives.

## Reproduce

From `visuaml-client/voxel-replay`, with the backend on the Python path and the named models loaded one at a time in LM Studio:

```powershell
python tools/collect_rule_audit_transfer.py $qwen4b audit-4b.json
python tools/collect_rule_audit_transfer.py $qwen9b audit-9b.json
python tools/evaluate_rule_audit_transfer.py evidence/local-compiled-written-rules.json audit-4b.json audit-9b.json audit-results.json
python -m unittest discover -s tools -p test_rule_audit.py
lean proofs/PartialAuditWitness.lean
```

[Fresh authoring records, evaluated orders, and indexed motifs](../../visuaml-client/voxel-replay/evidence/local-rule-audit-transfer.json)
