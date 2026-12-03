# Writing an attention cache without a donor

The [attention localization experiment](S_ATTENTION_CODE_EDIT.md) changed a notebook code by copying 12 key/value vectors from a second execution. This follow-up uses those same coordinates and asks whether the vectors can be computed from the recipient state and the desired code tokens.

## Native experiment

Qwen3.5-0.8B Base processes the original notebook and archive code, the country, and the distractor before an edit is calculated. The optimizer receives the two requested notebook tokens and the original archive and country targets. A differentiable replay measures the target's two teacher-forced token margins and the minimum margin of each protected read. The derivatives propose the edit. Exact full-vocabulary margins decide whether a proposal improves the objective. A completed edit is tested with greedy generation from the frozen weights.

The run uses the eight S-phase held-out requests with a fixed 3,072-scalar support. These cases previously tested donor copying. The examples provide a matched comparison and have already been observed during earlier research. The optimization is performed separately for each request, and it does not run the updated prefix until after the candidate has been scored. Eligibility depends on the original notebook, archive, and country reads. The donor reference may disturb a protected read and remains in the results.

The margin target is 0.5 logits for each requested token. Iteration budget is five, maximum step L2 norm is 1.5 in cache-vector units, and maximum total L2 norm is five. The objective penalizes guard margins that drop below the greater of zero and the original margin minus 0.25 logits. Greedy exact code, archive, and country jointly define behavioral success. The controls are the untouched recipient, a random edit on the same coordinates with the same L2 norm, a text correction, and the original donor cache copy. Measured optimization time excludes initial prefill and control evaluation.

The synthesized edit changed zero of eight exact codes and preserved both protected answers in all eight. The first requested token gained a median 3.66 logits and remained below the strongest alternative in every case. All eight optimizations reached the norm cap and took a median 54.0 seconds per request. The matched random edit also changed zero codes. The text correction returned six exact codes and preserved both guards on three of those requests. The unrestricted donor copy returned seven exact codes and preserved both guards on six of those requests.

## Two edits in one request

Use six independent code triples and put the notebook and delivery codes at different token addresses alongside an archive code. Freeze the Qwen layers and KV heads from the S experiment. Test each edit alone, combine the separately sourced writes in both orders, and compare with one cache populated from a prompt containing both new answers. Require the two requested answers and the protected archive to match exactly. Report baseline failures across all six fixtures before reporting patch-arm rates.

Two of six fixtures passed all four unedited-text checks. Both independent writes together gave three exact reads in both eligible fixtures, with identical readouts in both write orders. The joint donor copy also passed both. The notebook-only write passed one of two, and the delivery-only write passed both. The cache writes touched disjoint coordinates, so their order agrees by construction. The behavioral observation is that the model could read both changed values in the same cache while still returning the original archive value.

## Transfer to a new cache

Use six new code triples and serialize only the sparse difference between the original and updated cache records. Build a fresh cache from separately worded prompts with a changed header and distractor. One context preserves the edited tokens’ positions. Another shifts the positions and applies the keys as stored. A shifted failure can therefore come from positional encoding, changes in surrounding context, or both. The experiment uses an external stored update and known token addresses. Its lookup cannot address a context with no corresponding code record.

Score both protected reads and the new notebook answer. Compare the sparse update with rebuilding from the corrected source, appending a plain correction, retrieving the new value from a literal dictionary and adding it to the prompt, and returning the dictionary value directly for the notebook query. Timings use GPU synchronization. Transport and cached retrieval start from an existing target cache. The rebuild, correction, and uncached retrieval include prefill. Full rebuild assumes access to the corrected source. The dictionary comparison assumes a correctly identified key and, by itself, answers only that key.

All six source updates gave three exact reads. Of the twelve fresh contexts, ten met the clean-recall criterion. Transport succeeded in two of five same-offset contexts and two of five shifted contexts. Full reconstruction succeeded in all ten. Direct dictionary lookup returned all ten requested notebook values. Cached retrieval plus generation returned the new notebook value in seven contexts and preserved both old reads in five of those. The uncached retrieval text had four joint successes and the plain correction had zero. Cached and uncached retrieval present the same tokens with different prefill boundaries, and their results are reported separately.

Median patch-plus-read time was 1.88 seconds, compared with 2.52 seconds for rebuilding and reading and 2.42 seconds for cached retrieval and reading. Each sparse update occupied 12,288 bytes before metadata. The transport timing excludes source update acquisition and assumes the fresh target cache has already been built. The small timing sweep used fixed arm order. The measured speed advantage comes with a smaller number of correct answers.

## Attention and recurrent state

Cross sparse attention replacement with replacement of all recurrent and convolution state tensors from the updated source run. The four cells are the clean cache, attention alone, recurrent state alone, and the combination. Compare each with a fully rebuilt cache. The paired first-token margin interaction describes how the effects depart from addition at the output. It cannot resolve which recurrent layers or reads account for that difference. Also test the known donor direction clipped to the donor-free norm cap and report the unrestricted donor norms.

The unrestricted attention transplant returned the new value in seven of eight cases and passed all three reads in six. Recurrent replacement alone returned zero new values. Both replacements together returned all eight new values and passed all three reads in five cases. Every archive read survived the combined intervention. Three country reads failed. The first-token margin interaction ranged from −1.00 to −0.625 logits. These coarse replacements expose an interaction between the two state paths.

The full donor difference had a median norm of 46.08, compared with the synthesis cap of five. The known donor direction at norm five returned zero new values. This rules out using the restricted run to infer that the same coordinates cannot be written without a donor. A larger dose could also disturb the protected reads, so future dose comparisons should measure both kinds of error.

## Train for a bounded edit

Train the existing 515-parameter delta-memory model from identical initial states and episode batches for each seed. The recall-only objective predicts every stored label. The edit-aware objective also predicts a replacement label and the protected labels after a bounded rank-one edit. Training sees one update to an eight-record state. Evaluation uses independently generated episodes with eight or twelve records and tests up to four updates. Both arms use the same editor, per-write norm cap, and training-step budget. A cyclically shifted edit of the same norm is the sham. An episode succeeds only if all requested changes and all protected reads are exact. Training and evaluation share the same key vocabulary.

The deeper twelve-record episodes yielded the following aggregate exact episode counts across three seeds, with 3,072 episodes per cell.

| Training objective | Clean before edits | One edit | Two edits | Four edits | Four edits with originally exact recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Recall only | 2,759 | 2,793 | 2,811 | 2,832 | 2,562 of 2,759 |
| Edit aware | 2,865 | 2,878 | 2,906 | 2,912 | 2,734 of 2,865 |

Edit-aware training improved four-write success in all three seeds. Among episodes that were entirely correct before the edit, exact success after four writes went from 92.9% to 95.4%. Across all twelve-record episodes, correct recall of all four edited keys rose from 2,941 to 3,045, while correct recall of every protected key fell from 2,953 to 2,937. Neither arm solved a four-write episode under the sham edit. This tests learned editability in one small memory cell under a fixed editor and vocabulary.

## Reproduce

Run from `visuaml-client/voxel-replay` in a Python environment with NumPy, PyTorch and the Qwen3.5 Transformers implementation. Set `$checkpoint` to the local Qwen3.5-0.8B Base snapshot ending in `dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68`. Run the four CUDA experiments serially. The tiny-memory pilot runs on CPU.

```powershell
$footprint = "evidence/local-s-attention-code-edit.json"
python tools/qwen_donor_free_attention.py $checkpoint $footprint donor-free.json
python tools/qwen_attention_write_composition.py $checkpoint $footprint composition.json
python tools/qwen_attention_write_transfer.py $checkpoint $footprint transfer.json
python tools/qwen_memory_system_interaction.py $checkpoint $footprint interaction.json
python tools/train_memory_editability.py editability.json
```

The checked receipts record exact greedy token IDs and the first-token margin for each read. Compare each intervention against its own clean arm. For Qwen, the reported counts are descriptive for one checkpoint on these fixtures.

## Persistent-memory decision test

The next test should teach the model a new association once, start an independent request whose text never contains either code, and ask for both exact recall and a computation that depends on that association. Include a native lookup with versioned records, a strong retrieval-and-prompt arm, a full history replay, and a small adapter updated on the same sequence as the cache method. Freeze which requests require updating and keep old, conflicting, and irrelevant records in the evaluation. Measure old and new answer accuracy, total time to learn and read, and stored bytes as the number of changes grows.

Routing a fact to attention or recurrence needs evidence across workloads. Use exact lookup as one workload and an accumulated rule or running statistic as another. Compare the two fixed allocations and a learned allocator on the same records and cost budget. The interaction experiment here uses one lookup format, so it can help locate mechanisms for that follow-up.

The existing [causal WASM replay](../../visuaml-client/voxel-replay/tools/replay_causal_wasm_bridge.py) can check a supported WASM operation trace against Wasmtime and the synthesized decoder. The next WebAssembly experiment would let a model emit a bounded program once and reuse it across requests. The program can retrieve a versioned record, select a tensor operation, and call a typed editor that accepts a small update. Keep tensor storage and large kernels on the device. Compare the same logic executed as repeated model calls, as a generated program, and as a hand-written resolver. A separate hypernetwork arm should produce a temporary cache update or a low-rank adapter for the same task. Measure program generation, compilation, calls across the runtime boundary, state updates, verification, and correct answers end to end. This gives a break-even measurement as the number of reuses grows.
