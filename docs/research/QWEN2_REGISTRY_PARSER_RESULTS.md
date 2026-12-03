# Registry parsing and model expression

The [parser protocol](QWEN2_REGISTRY_PARSER_PROTOCOL.md), narrow parser and runner were committed as `7538a36` before the local run. On eight fresh value pairs in the same synthetic sentence format, the deterministic parser extracted the expected previous and revised values in **8/8** cases. Its unit tests also rejected a mismatched historical note, an unchanged value and extra trailing text. The parser accepts only this explicit grammar and does not verify whether a record is authoritative.

| Arm | Correct first generated token | Correct first generated word within six tokens | Both earlier guard tokens correct |
| --- | ---: | ---: | ---: |
| Original record | 0/8 | 0/8 | 8/8 |
| Parser-resolved statement appended | 5/8 | 5/8 | 8/8 |
| Fresh context reconstructed from parser output | 5/8 | 5/8 | 8/8 |

The first-token comparison alone was misleadingly incomplete: the original arm first emitted a standalone space in all eight cases. We committed a [continuation protocol](QWEN2_REGISTRY_CONTINUATION_PROTOCOL.md) as `2dcd426` and replayed all cases, requiring identical input tokens and first generated tokens. In that diagnostic, the original arm continued with digits and produced no ASCII word within the six-token horizon in all eight cases. Thus 0/8 is a short-continuation result, not proof that no later answer would be correct. The assisted arms' first-word scores remained 5/8, but the cases they got right were not identical.

Median parser execution was about 15 microseconds; median native model-call times were 0.406 s for original text, 0.460 s for appended evidence, and 0.343 s for reconstruction. Calls were sequential, prompts had different lengths, and these measurements exclude model loading, tokenization, persistence, continuation generation, and human engineering. They are not a controlled end-to-end cost comparison.

The results separate the two stages in this small workload: the explicit-format parser resolved the update on all eight records, while Qwen did not always express its result as the expected next word. These are fresh values in a known synthetic template, with two teacher-forced guards. They do not establish performance on arbitrary documents, verify source authority, measure real retrieval or version conflicts beyond the grammar, prove old-task retention, or demonstrate continual learning. The two [initial](../../visuaml-client/voxel-replay/evidence/local-qwen2-registry-parser.json) and [continuation](../../visuaml-client/voxel-replay/evidence/local-qwen2-registry-continuations.json) receipts preserve every context, token and output.

Reproduce from `visuaml-client/voxel-replay`, with the compatible isolated Transformers environment and local backend on `PYTHONPATH`, using `python -m unittest discover -s tools -p test_registry_text.py`, `python tools/bench_qwen2_registry_parser.py <checkpoint> <initial-output>`, and `python tools/bench_qwen2_registry_continuations.py <checkpoint> <initial-output> <continuation-output>`.
