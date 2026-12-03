# How the requested label changes registry answers

The [protocol](QWEN2_REGISTRY_LABEL_EFFECT_PROTOCOL.md) and runner were committed as `77c7fe5` before the local run. For each record, the old value, revised value and repeated historical note were identical; only the final requested noun changed. All values were color words. We greedily generated up to six tokens and scored the first alphabetic or numeric content against the revised value.

| Record set | Final label | Revised value first | Old value first | Numeric content first |
| --- | --- | ---: | ---: | ---: |
| Original eight | code | 0/8 | 0/8 | 8/8 |
| Original eight | color | 5/8 | 3/8 | 0/8 |
| Original eight | word | 2/8 | 6/8 | 0/8 |
| Fresh eight pairs | code | 0/8 | 0/8 | 8/8 |
| Fresh eight pairs | color | 6/8 | 2/8 | 0/8 |
| Fresh eight pairs | word | 2/8 | 6/8 | 0/8 |

The original eight `code` prompts reproduced their previous input and first generated token exactly. On both sets, asking for a `code` led with digits, while asking for a `word` or `color` led with one of the stated values. Among the latter, `color` more often produced the revised value and `word` more often repeated the historical value. Thus the poor raw-code result combined an answer-format effect with an unresolved revision-selection problem; changing the label did not solve every case.

This is a causal text intervention for the specific prompts, but the labels do not have identical meanings: `color` reveals the type of the expected answer, whereas `code` commonly suggests a number. It does not establish that Qwen stores a particular internal variable, understands arbitrary revision histories, or would behave similarly under different formats or models. The eight fresh pairs use the same synthetic template and checkpoint as development; they are not independent task families. Six-token greedy continuations are not full-answer quality or old-task retention tests.

Reproduce from `visuaml-client/voxel-replay`, with the compatible isolated Transformers environment and local backend on `PYTHONPATH`: `python tools/bench_qwen2_registry_label_effect.py <checkpoint> evidence/local-qwen2-registry-parser.json <output>`. The [receipt](../../visuaml-client/voxel-replay/evidence/local-qwen2-registry-label-effect.json) records every prompt, token sequence and output.
