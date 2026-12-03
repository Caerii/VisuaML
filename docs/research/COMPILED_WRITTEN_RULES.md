# Compile written rules once and audit the decisions they produce

The native cache experiment recovered both edited facts without changing the model's written decisions. This experiment gives the model a different job. It translates a rule once, before it sees any record values. A small typed interpreter then applies that rule to the version of the records requested at each read. The comparison asks the same model to decide each request with the correct current records already supplied.

## Rule language and benchmark

Each rule compares literal codes against notebook, archive, and dispatch records. The comparisons produce three Boolean inputs. The expression can use conjunction, disjunction, negation, exclusive-or, and exactly-one. The model returns the three literals, its expression, and the answer label for a positive outcome. A bounded parser accepts only those operations. It compiles the expression to an eight-bit truth table and uses one indexed bit at each read. The infix parser inspects a restricted syntax tree without evaluating it as Python.

The corpus crosses four logic structures with two scenarios and two phrasings, for sixteen distinct written policies. This removes the earlier coupling between logical connective and scenario. Each policy runs through all eight match combinations in a shuffled sequence, creating fresh record revisions. The audit and replay use different nonmatching code strings. After the stream completes, every historical tick is read again from the version store to verify that later updates have not changed the old records.

Each model gets two authoring prompts, one requesting postfix and one permitting parenthesized infix. The models see the written policy and grammar but no example decisions for the particular policy. Direct calls receive the current record values and the same written policy. The infix run shares the recorded direct calls with the postfix run and checks the rule text, valuation order, and expected answers. Both model runs use constrained JSON and request reasoning off.

## What the audit buys

A typecheck establishes that the expression can run. An independent audit first checks all three literal bindings against the fixture, then compares program answers against labels for one all-matching case, four cases with zero or one match, or all eight Boolean valuations. On rejection the hybrid uses the direct-model answer. The label count includes checks through the first failure. The benchmark supplies the literal bindings and decision labels from an independent annotation of each policy.

The distinction shows up even with an executable program. In the 4B postfix pilot, the model compiled “a dispatch match is sufficient, otherwise both notebook and archive must match” to just the dispatch check. The program passed the all-match check and all four zero-or-single-match checks. It failed the case where only notebook and archive matched, which is exactly the omitted alternative.

For fixed literal bindings and a fixed output-label mapping, enumerating the 255 wrong Boolean truth tables gives 127 false passes with one checked row, 15 false passes with four checked rows, and none with all eight. These counts describe the possible functions, independently of what either model happens to produce. Lean proves that each compiled bit equals expression evaluation for that valuation, including the exact-one operator. The audit result is conditional on the literal bindings and independently correct labels. Auditing every Boolean combination grows exponentially with the number of comparisons.

## Local results

The tests used Qwen3-4B Instruct 2507 Q4_K_S and Empero Qwen3.8-9B Distill Q4_K_M in LM Studio on the local RTX 3080 with a 2,048-token context.

| Model and authoring prompt | Well-typed programs | Programs that pass all eight checks | Unchecked decisions correct | Audited decisions correct, with fallback | Timed audited work |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4B, direct per request | — | — | — | 66/128 | 32.1 s |
| 4B, postfix with example | 1/16 | 0/16 | 7/128 | 66/128 | 42.4 s |
| 4B, infix with example | 16/16 | 12/16 | 124/128 | 113/128 | 19.0 s |
| 4B, infix without example | 10/16 | 10/16 | 80/128 | 105/128 | 23.0 s |
| 9B, direct per request | — | — | — | 79/128 | 98.0 s |
| 9B, postfix with example | 6/16 | 0/16 | 26/128 | 79/128 | 123.0 s |
| 9B, infix with example | 16/16 | 0/16 | 80/128 | 79/128 | 120.5 s |
| 9B, infix without example | 13/16 | 10/16 | 95/128 | 107/128 | 61.9 s |

The 4B model often wrote infix even when asked for postfix. Accepting ordinary Boolean syntax removed that format barrier. The 9B model with an example wrote the exact example expression in all sixteen policies while correctly copying each policy's literals. Removing the example produced ten fully correct programs. For the 4B model the example improved the chance of obtaining an executable program, but it also induced two copies of the example and two other semantic errors. The interaction is specific to the tested checkpoints and prompts.

An offline retry replay uses the other authoring prompt only after the first fails its exhaustive audit. For the 4B model, example-first admitted 15/16 programs and reached **124/128** correct decisions, with 144 audit labels and 15.6 seconds of measured components. Starting without the example reached the same 124 decisions with 124 labels and 17.0 seconds. For the 9B model, neither retry sequence admitted any additional program beyond the ten admitted without an example. The audit helps identify which program to run. A second generation only pays when it produces correct programs the first prompt misses.

Times include measured model calls, checks, and local program execution or fallback. The baseline's direct calls are reused in all replay comparisons. Cold model loading, shared record updates, and time to obtain independent audit labels are excluded. The experiment therefore measures machine-side break-even under supplied labels. It leaves deployment costs and general natural-language policy verification open. All 128 historical snapshots per model and authoring mode replayed exactly. The 9B postfix pilot recorded its source hash at exit after the script had been extended for the next run. The subsequent runs captured the authoring source hash at the start. The receipt preserves the pilot hash as emitted and the exact shared direct-baseline receipt hashes.

## Reproduce

From `visuaml-client/voxel-replay`, expose the local model through LM Studio and add the backend to the Python path.

```powershell
python tools/bench_compile_written_rules.py $model postfix.json --notation postfix
python tools/bench_compile_written_rules.py $model infix.json --notation infix --baseline postfix.json
python tools/bench_compile_written_rules.py $model no-example.json --notation infix --omit-example --baseline postfix.json
python -m unittest discover -s tools -p test_boolean_rule.py
lean proofs/BooleanRuleMask.lean
```

[Local per-policy receipt, direct calls, and retry replay](../../visuaml-client/voxel-replay/evidence/local-compiled-written-rules.json)
