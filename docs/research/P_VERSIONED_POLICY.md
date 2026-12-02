# Local language models on versioned policy documents

Can a previously validated document workflow answer a new policy question accurately and cheaply? Test questions about purchasing approval and incident handover sign-off on the same local checkpoint, one model at a time.

## Test design

The packets are authored, realistic synthetic documents. They contain dated revisions, scope changes, a prospective draft, informal guidance, an exception, binding cross-references, a missing schedule, and conflicting records. Hold out entire packets, including their dates, role assignments, team names, document IDs and wording. The same governing semantics recur across packets. This tests transfer across new revisions and surface details inside a known grammar. Real policy interpretation, document ingestion and human review costs remain unmeasured.

There are three development packets and eight held-out packets for the full Qwen run. Each packet has seven questions. A common 14-question transfer slice takes both workloads, one held-out packet each, with implicit link cases that force model use. The same questions and scoring apply across the transferable model suite. The eight-packet run has stronger replication. Two-packet figures serve as descriptive cross-model checks.

| Arm | What it can do |
| --- | --- |
| BM25 + model | Lexical retrieval over rendered documents, then one structured model answer. |
| Date and scope | Use binding status, effective date, expiration, scope and an explicit approver. Resolve equal-priority conflicts, and leave unsupported questions unanswered. |
| Date and scope + model | Use the same deterministic results, then add governing anchors to the lexical retrieval prompt for unresolved cases. |
| Static references + model | The date-and-scope workflow plus the same conservative explicit-reference compiler, available on every applicable question. Unresolved questions keep the ordinary retrieval prompt. |
| VisuaML | Learn whether to enable that compiler and a shorter applicability-filtered retrieval route on the source packets. Transfer the frozen choices to held-out questions and checkpoints. |

The compiler follows recognized binding references with explicit IDs, checks target dates and scope, and refuses cycles and unrecognized prose. It can abstain on a missing binding dependency. Named references in ordinary prose reach the model. The static reference arm has comparable algorithmic access. This makes the extra benefit of calibrated routing testable beyond the value of a known hand-written rule.

Every model arm receives the case question, the document text selected by its retrieval path, and a shared instruction. The schema allows only IDs present in that prompt. A correct overall result requires both the correct role and the complete exact set of governing citations. Role-only accuracy is recorded separately. A first exploratory prompt used a sample citation and sometimes elicited that literal ID. That run is preserved as a diagnostic. The confirmation changed the prompt and schema before opening fresh packets.

Local wall totals include retrieval, routing, API calls, parsing and scoring. Measured model startup and the time spent validating the VisuaML routes are accounted for separately when relevant. Test-arm order is shuffled per case. Models run sequentially. Ollama and LM Studio have different engines, quantizations and response budgets, so latency comparisons are made within each checkpoint. Model versions, runtime settings, training-route evidence, fallback responses and packet digests remain in local receipts.

## Qwen3-4B confirmation

| Arm | Correct role | Exact role and citations | Model calls | Measured total time |
| --- | ---: | ---: | ---: | ---: |
| BM25 + Qwen | 16/56 | 1/56 | 56 | 66.001 s |
| Date and scope | 32/56 | 32/56 | 0 | 0.001 s |
| Date and scope + Qwen | 40/56 | 32/56 | 24 | 28.471 s |
| Static references + Qwen | 46/56 | 46/56 | 10 | 11.222 s |
| VisuaML | 46/56 | 46/56 | 10 | 11.478 s |

Validating the routes on the source packets cost 31.22 s, including Qwen startup on that run. The VisuaML confirmation cost plus the entire one-time validation run was 42.69 s. The online comparison above uses the already validated routes. Model startup for the shared warmed Ollama checkpoint is included in source work. The figures are local wall time and omit real acquisition labor.

- Versus Date and scope + Qwen, the paired packet-bootstrap interval for VisuaML's joint accuracy difference was [+17.86, +35.71] points.
- Versus Static references + Qwen, the paired packet-bootstrap interval for VisuaML's joint accuracy difference was [+0.00, +0.00] points.

| Case type | Resolver + Qwen | Static links + Qwen | VisuaML |
| --- | ---: | ---: | ---: |
| historical | 8/8 | 8/8 | 8/8 |
| boundary | 8/8 | 8/8 | 8/8 |
| scoped | 8/8 | 8/8 | 8/8 |
| delegated | 0/8 | 3/8 | 3/8 |
| chain | 0/8 | 3/8 | 3/8 |
| missing | 0/8 | 8/8 | 8/8 |
| conflict | 8/8 | 8/8 | 8/8 |

- BM25 + Qwen delivered every governing document in 40/56 model prompts. It still missed joint correctness in 39 of the covered prompts.
- Date and scope + Qwen delivered every governing document in 16/24 model prompts. It still missed joint correctness in 16 of the covered prompts.
- Static references + Qwen delivered every governing document in 5/10 model prompts. It still missed joint correctness in 5 of the covered prompts.
- VisuaML delivered every governing document in 10/10 model prompts. It still missed joint correctness in 10 of the covered prompts.

## Same-packet cross-model comparison

Each cell reports joint accuracy as correct/14 and the measured online total in seconds. The Qwen3-4B row reuses its matching questions from the full run. LM Studio model-load time is reported separately and can be added once to each arm that calls that model. Ollama request totals include any load time that occurred on those requests.

| Checkpoint and runtime | Retrieval | Resolver + model | Static links + model | VisuaML | LM Studio load |
| --- | ---: | ---: | ---: | ---: | ---: |
| qwen3:4b · Ollama | 0/14 · 16.45 | 8/14 · 6.53 | 10/14 · 4.41 | 10/14 · 4.53 | — |
| gemma-4-e4b-claude-abliterated · lmstudio | 0/14 · 40.48 | 8/14 · 17.01 | 10/14 · 10.72 | 10/14 · 10.82 | 12.78 s |
| qwen_qwen3-4b-instruct-2507 · lmstudio | 2/14 · 11.70 | 8/14 · 4.48 | 10/14 · 2.87 | 11/14 · 3.31 | 6.60 s |
| qwen/qwen3-4b-thinking-2507@q4_k_m · lmstudio | 0/14 · 28.60 | 8/14 · 11.15 | 10/14 · 7.92 | 10/14 · 7.92 | 8.33 s |
| qwen2vl-model-2b-instruct-spatial-information-v1 · lmstudio | 0/14 · 20.69 | 9/14 · 8.35 | 10/14 · 5.36 | 10/14 · 6.46 | 8.39 s |
| qwen3.5-9b-vlm · lmstudio | 0/14 · 50.59 | 8/14 · 20.63 | 10/14 · 13.70 | 10/14 · 14.22 | 25.47 s |
| qwen3.8-9b-distill · lmstudio | 0/14 · 37.48 | 8/14 · 14.68 | 10/14 · 9.53 | 10/14 · 10.14 | 21.30 s |
| gemma3:4b · ollama | 0/14 · 40.14 | 8/14 · 12.34 | 10/14 · 7.81 | 10/14 · 7.91 | — |
| llama3.2:3b · ollama | 0/14 · 20.82 | 8/14 · 5.38 | 10/14 · 3.58 | 10/14 · 3.71 | — |
| Ternary-Bonsai-2-27B-PTQ1_0.gguf · LM Studio + Prism 1.0.0 | 0/14 · 104.96 | 8/14 · 40.46 | 10/14 · 25.99 | 10/14 · 27.93 | 23.31 s |
| Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf · LM Studio + Prism 1.0.0 | 0/14 · 52.74 | 8/14 · 17.87 | 10/14 · 11.39 | 10/14 · 12.80 | 6.64 s |
| Ternary-Bonsai-2-9B-PTQ1_0.gguf · LM Studio + Prism 1.0.0 | 0/14 · 46.49 | 8/14 · 18.24 | 10/14 · 11.86 | 10/14 · 12.66 | 7.05 s |
| Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf · LM Studio + Prism b12232 MTP | 0/14 · 28.19 | 8/14 · 10.18 | 10/14 · 6.66 | 10/14 · 7.30 | 9.77 s |

The standalone resolver cost is shared across qualified model trials and scored 8/14 on this slice.

Twelve unique installed checkpoint files completed this slice, with one of them also tested on the updated Prism MTP runtime. Qwen3-Coder-30B exceeded the free GPU memory and Gemma 4 12B was stopped after two 85-second request timeouts. Stock LM Studio and the installed Prism 1.1.0 failed the Bonsai load attempts. The working Prism paths and the draft test are documented in the [Bonsai runtime notes](P_BONSAI_RUNTIME.md).

gemma-4-e4b-claude-abliterated · lmstudio had 0 request errors and 28 unparseable model answers. These fail the primary endpoint and are retained in the cost total.

qwen/qwen3-4b-thinking-2507@q4_k_m · lmstudio had 0 request errors and 28 unparseable model answers. These fail the primary endpoint and are retained in the cost total.

qwen3.5-9b-vlm · lmstudio had 0 request errors and 28 unparseable model answers. These fail the primary endpoint and are retained in the cost total.

qwen3.8-9b-distill · lmstudio had 0 request errors and 28 unparseable model answers. These fail the primary endpoint and are retained in the cost total.

Ternary-Bonsai-2-27B-PTQ1_0.gguf · LM Studio + Prism 1.0.0 had 0 request errors and 28 unparseable model answers. These fail the primary endpoint and are retained in the cost total.

Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf · LM Studio + Prism 1.0.0 had 0 request errors and 28 unparseable model answers. These fail the primary endpoint and are retained in the cost total.

Ternary-Bonsai-2-9B-PTQ1_0.gguf · LM Studio + Prism 1.0.0 had 0 request errors and 28 unparseable model answers. These fail the primary endpoint and are retained in the cost total.

Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf · LM Studio + Prism b12232 MTP had 0 request errors and 28 unparseable model answers. These fail the primary endpoint and are retained in the cost total.

[Frozen cases, timing, and raw output receipts](../../visuaml-client/voxel-replay/evidence/local-p-versioned-policy.json)

## Interpretation

VisuaML's gain over date-and-scope plus Qwen came from recognizing explicit binding references and handling a missing dependency. The static compiler supplied the same gain, with slightly lower online cost and no calibration. Shorter retrieval context put the needed documents in all ten remaining Qwen prompts, and all ten still missed the strict answer-and-citation endpoint. This fixes the bottleneck to work on. Better model reasoning or a better deterministic interpretation of implicit references can help where retrieval alone did not.

The cross-model pass used the same 192-token output cap within LM Studio to test each checkpoint as configured. Some default thinking templates spent that budget before emitting an answer. In particular, the updated Bonsai MTP checkpoint used 192 tokens and returned empty answer text on all 28 model calls. Those are real failures of this serving protocol. They cannot rank checkpoint capabilities with adequate thought budgets or explicitly disabled thinking. The standalone resolver and compiler bypass those calls. The one additional correct case with VisuaML on the 4B Instruct checkpoint is descriptive, given the two-packet transfer slice.

The [Bonsai control](P_BONSAI_RUNTIME.md#policy-comparison-with-thinking-disabled) reran this slice with thinking disabled. All 28 model calls returned parseable text, and the VisuaML and static reference workflows still tied at 10/14.

## Reproduce locally

From `visuaml-client/voxel-replay`, use the local research Python and fresh output paths. The runner checks installed model memory estimates and reports models it could not load. It only unloads models it started.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
python tools/test_versioned_policy.py
python tools/evaluate_p_policy.py P/qwen --backend ollama --model qwen3:4b --full
python tools/run_p_local_models.py P/cross P/qwen/calibration.json
```
