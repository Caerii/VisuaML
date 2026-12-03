# Can a model-written policy program pay for itself?

Qwen3-4B-Instruct-2507 wrote the filters and priority rule for a versioned policy resolver. VisuaML compiled its expressions to WebAssembly, checked 648 combinations of dates, authority, scope, and weights, then ran the same program on held-out requests. A small hypernetwork inferred a new scope-precedence weight from four prior decisions and passed it to that program at request time.

## What the prototype does

The model writes an eligibility test for authority, scope, start date, and expiration, plus a score for eligible records. A restricted expression language admits integer operations and named inputs. The compiler handles the module, guards, and ABI. The generated ranker has a bounded expression size and no imports. The existing VisuaML resolver handles ties, explicit approvers, and binding references after ranking. Thus the native and WASM arms use the same interpretation of document text and differ in how they rank records. The direct model arm gets each complete packet and produces the role and source IDs in one call.

The generated rule accepts a scope bonus at run time. For example, with a 60-day bonus, an exact-team rule wins over a global rule published 20 days later, while a global rule published 100 days later wins. The 371-parameter hypernetwork converts four past decisions into a quantized bonus chosen from 0, 60, or 1,000,000 days. It learns on synthetic episodes. Held-out calibration examples include different date-gap ranges, new teams, dates, and policy IDs. The hand-written resolver infers the same bonus by checking the three allowed values against the same four observations. The fixed WASM arm always gives exact-team rules priority.

Joint accuracy requires the correct role and the exact controlling sources. For break-even, the WASM arm needs at least as many joint successes by a given request and no more accumulated time. Sustained break-even also requires that condition on all subsequent measured prefixes. Model startup is charged once to each Qwen arm. The generated arm also pays for authoring, compilation, validation, reload, and hypernetwork training on the adaptation stream. The conservative comparison additionally charges all three failed authoring formats explored during development. Human engineering time is outside these machine totals.

## First local sweep

The first sweep used four policy packets and 18 paired adaptation questions. The same frozen hypernetwork was also scored on 180 questions across 60 adaptation episodes. Times include compute start-up for the relevant arm, plus per-episode weight inference where needed.

| Workload | Generated WASM | Repeated Qwen | Hand-written resolver |
| --- | ---: | ---: | ---: |
| Policy packets | 22/28 · 9.08 s | 4/28 · 25.89 s | 22/28 · 0.76 ms |
| Precedence adaptation | 18/18 · 11.76 s | 4/18 · 19.40 s | 18/18 · 0.68 ms |

WASM reached sustained break-even after **2 policy questions** and **6 adaptation questions**. Including 13.52 seconds of unsuccessful authoring attempts moved the policy crossover to 23 and put the adaptation crossover beyond the 18-question sweep. A single successful authoring call took 1.01 seconds, and hypernetwork training took 2.72 seconds. The resolver remained faster with identical joint accuracy in both workloads. Its missed policy cases required resolving references described only in prose.

The adaptation run inferred the correct precedence weight in all 60 episodes. It answered 180/180 questions, compared with 120/180 for the fixed-weight WASM arm. Both answered all 60 protected questions with expired local records correctly. The evidence supports changing one parameter of a known rule family from examples. Continual learning inside the language model remains an open experiment.

## Expanded local sweep

The frozen program was reused on all eight policy packets and a 36-question adaptation comparison. This second sweep includes the first sweep's cases, so the larger counts give broader coverage within the same generator rather than independent replication.

| Workload | Generated WASM | Repeated Qwen | Hand-written resolver |
| --- | ---: | ---: | ---: |
| Policy packets | 46/56 · 8.89 s | 7/56 · 44.88 s | 46/56 · 1.99 ms |
| Precedence adaptation | 36/36 · 11.98 s | 12/36 · 29.69 s | 36/36 · 1.10 ms |

The crossover arrived after one policy question and eight adaptation questions. Charging unsuccessful authoring moved those figures to 22 and 30. The first policy question in the expanded sweep was slower to serve than in the first sweep, so the single-query crossover is sensitive to initialization and order. The ten policy failures were five delegated and five chained questions with effectively implicit references. At the same paired adaptation questions, fixed-weight WASM passed 18/36.

## Execution overhead and independent requests

A separate CPU sweep moved the per-document loop inside WASM. Over 20 shuffled repeats of all 56 policy questions, the median total dropped from 86.35 ms with individual WASM calls to 4.99 ms with one call per question. The native resolver took 0.97 ms. Every answer matched across implementations. The measured 17.3× improvement comes from reducing host–guest crossings.

The runtime stored all 60 inferred weights using VisuaML's versioned snapshot format. The snapshots occupied 32,210 bytes total, including metadata. A fresh Python process recompiled the program, opened versioned snapshots, and reproduced all 120 answers, including 59 reads of previously registered versions after a newer write. The old answers survived, and the loader rejected a snapshot with a mismatched version. Restoration plus reads took 0.17 seconds inside that process, with 4.84 seconds of total cold subprocess time. The persisted payload contains the learned precedence weight. Fresh requests use the selected policy version and the new document packet.

## Reproduction

Use the local LM Studio Qwen3-4B-Instruct-2507 Q4_K_S model under the identifier `visuaml-wasm-qwen`, with a 4,096-token context. The tests ran on an RTX 3080 with CPU Wasmtime 51.0.0. Run in `visuaml-client/voxel-replay` with the local backend importable and NumPy, Torch, and Wasmtime available. Record the measured model load wall time as a single JSON number in `load.json`.

```powershell
python tools/wasm_policy_program.py program.json
python tools/bench_wasm_hypernetwork.py program.json load.json benchmark.json
python tools/bench_wasm_policy_runtime.py program.json benchmark.json runtime.json
```

Use `--policy-packets 4 --model-episodes 9` for the first sweep. The runtime sweep can use the checked program and benchmark receipts without running Qwen. Its results concern one local workload and the specific runtime boundary measured here.

[Generated program, attempts, and model identity](../../visuaml-client/voxel-replay/evidence/local-u-wasm-program.json) · [Accuracy and break-even receipt](../../visuaml-client/voxel-replay/evidence/local-u-wasm-hypernetwork.json) · [Batching and snapshot receipt](../../visuaml-client/voxel-replay/evidence/local-u-wasm-runtime.json)
