# The model can recall both edits and still ignore them in a decision

The earlier [rule-chain experiment](COMPOSED_RULE_UPDATES.md) used a fixed router around learned reads. This follow-up asks the model itself to apply a written rule to two records. It compares a native cache intervention with explicit current evidence. The decision tests were specified before any cache optimization.

## Native cache experiment

Frozen Qwen3.5-0.8B-Base starts from the Austria and Greece notebook and archive fixtures used in the earlier write-order experiment. Each code occupies a disjoint two-token span. The prior attention footprint determines which cache entries can change. We compare fixed independently fitted patches, sequential refitting in either order, and a simultaneous fit of both code readouts with the country readout protected. Each combined patch has the same L2 cap of 46. The simultaneous fit uses both literal code questions and the country question. It sees none of the decision questions.

For each fixture, eight questions cross old and new code predicates and two written rules. One rule requires both comparisons to succeed and the other requires at least one. Four questions need a different answer after updating the two records, with two A and two B answers in that subset. The full native set is not label-balanced. Every cache arm within a fixture sees the same questions. We measure the A/B preference and check whether the corresponding token also wins across the full vocabulary. An auxiliary resolver reads both exact code strings from separate native recall probes and applies the known rule outside the model. This tests whether the changed information is accessible at all.

| Arm | Exact current direct recall, including country | Correct native decisions | Correct where revisions should change the decision | Correct from recall probes plus resolver |
| --- | ---: | ---: | ---: | ---: |
| Frozen | 0/2 by construction, 2/2 on the old controls | 8/16 | 4/8 | 8/16 |
| Independent fits applied together | 0/2 | 8/16 | 4/8 | 0/16, zero covered |
| Notebook first | 1/2 | 8/16 | 4/8 | 12/16 |
| Archive first | 2/2 | 8/16 | 4/8 | 16/16 |
| Simultaneous fit | 2/2 | 8/16 | 4/8 | 16/16 |
| Rebuild from corrected text | 1/2 | 8/16 | 4/8 | 8/16, eight covered |
| Append a correction note | — | 8/16 | 4/8 | — |

Every arm emitted the same eight choices in both fixtures. None switched a decision relative to the frozen cache, even though eight paired questions called for a switch. The simultaneous fit made both updated records recoverable to the external resolver with less realized norm than archive-first sequential fitting on both fixtures, 12.61 versus 14.89 and 12.46 versus 16.70. Independent patch composition still failed both direct checks.

On the eight required switches, the simultaneous patch moved the A/B margin away from the correct current answer four times and left it unchanged four times. The largest absolute margin change was 0.1875 logit units. A literal readout can recover the updated facts while the model decision remains insensitive to them under these written prompts. The corrected-text and appended-note controls had the same decision failures, so those failures cannot be assigned to cache fitting alone. The native experiment uses two reused fixtures and two fixed prompt forms. It measures single-token decisions, with no claim about complete responses or performance on broader policy language.

## Versioned evidence with instructed models

Eight new synthetic worlds use randomized codes. In each world the full packet contains two approved revisions and one pending proposal per record, shuffled together. Current-only evidence gives the latest approved values from the version store. Stale-only evidence gives the previous approved versions. Each packet variant receives eight identical questions, balanced for A and B under either version. Exact resolution applies the annotated rule to approved values. The language model has to infer the rule from text.

The first Qwen3-4B pilot asked for a single letter and capped generation at eight tokens. It often started an explanation and ran out of tokens. Full logs produced 64/64 invalid replies and current-only records produced 56/64. Those figures measure an output contract failure. The follow-up constrains the response to a JSON object with an A/B decision and keeps it distinct from unconstrained generation.

The 9B model with its default reasoning settings exhausted the 24-token schema run on all 192 calls. The matched direct-answer runs request reasoning off for both models and keep the same cue, schema, and token cap. An endpoint can enforce the final output format while the model still spends its token budget before reaching that output. LM Studio documents a separate reasoning control in its native endpoint. [LM Studio chat API](https://lmstudio.ai/docs/developer/rest/chat)

| Direct-answer arm | All revisions, 64 decisions | Current only, 64 decisions | Stale only, 64 decisions | Required switches, full → current |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-4B Instruct 2507 Q4_K_S | 48 | 55 | 39 | 16 → 24 of 32 |
| Empero Qwen3.8-9B Distill Q4_K_M | 42 | 48 | 40 | 17 → 24 of 32 |
| Exact resolver with annotated rules and current values | — | 64 | — | 32 of 32 |

Both models produced valid JSON on all calls with reasoning off. Filtering the full log to approved current records rescued eight Qwen3-4B decisions and seven 9B decisions, and each model lost one correct decision. With current evidence both models scored **32/32** on the dispatch template. They differed on the clerk template, with **23/32** for the 4B model and **16/32** for the 9B model. The template changes phrasing and scenario along with its logical connective. This comparison cannot attribute the gap to conjunction versus disjunction alone. The tested settings do not measure the 9B model's accuracy with a longer reasoning budget.

These controls suggest distinct admission checks for an eventual edit that changes behavior. First establish exact decision performance from correct evidence on the intended receiving model. Then test whether the native edit induces the required before-and-after switch without harming unchanged decisions. The versioned resolver offers a correctness baseline for the fixed rule family. It receives parsed rules, so its score leaves natural-language interpretation outside scope.

## Reproduce

From `visuaml-client/voxel-replay`, use the local native Hugging Face checkpoint and the research Python environment. For the instructed runs, expose the local model in LM Studio under a dedicated identifier.

```powershell
python tools/bench_native_rule_language.py $qwen evidence/local-s-attention-code-edit.json native-rules.json
python tools/bench_language_rule_controls.py $lmstudio_id language-control.json --answer-format schema --reasoning-off
python -m unittest discover -s tools -p test_native_rule_language.py
```

[Native per-decision receipt](../../visuaml-client/voxel-replay/evidence/local-native-rule-language.json) · [4B versioned evidence receipt](../../visuaml-client/voxel-replay/evidence/local-language-rule-control-4b.json) · [9B versioned evidence receipt](../../visuaml-client/voxel-replay/evidence/local-language-rule-control-9b.json)
