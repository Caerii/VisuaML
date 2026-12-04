# Keep the attention history shared across candidate edits

VisuaML can test several edits to Qwen’s recurrent memory against the same prompt. Each candidate needs a private copy of the memory it changes. The attention keys and values for the prompt before the edit describe the same history for every candidate. The [previous cache fork](QWEN_BATCHED_CACHE_FORKS.md) borrowed that history, then the standard append copied it into every branch on the first forward pass.

The experimental reader keeps one copy of those keys and values. Each branch stores only its new tokens and recurrent state. A grouped matrix multiplication reads the common prefix for every candidate. Each query also reads its own branch’s causal tail. The reader combines the two reads by bringing their weighted sums and normalizing masses to the same score scale before dividing.

For scores in a segment, the summary consists of its maximum score, the sum of exponentials shifted by that maximum, and the value-weighted sum using those same exponentials. For a union of segments, take their largest maximum, rescale both sums from each segment to that maximum, then add them. In exact arithmetic, the result equals a single softmax over the union. Fully masked positions contribute zero mass. This is the same attention composition principle described in [FlashInfer’s recursive attention documentation](https://docs.flashinfer.ai/tutorials/recursive_attention.html).

The merge is associative in exact arithmetic because each intermediate summary represents the same sums over its part of the history. A verified variant could therefore merge several disjoint history blocks. The cache can be shared only where branches have identical keys and values. Each candidate still produces its own query and computes its own weights over the common history.

## Local comparison

Qwen3.5-0.8B-Base and Qwen3.5-2B-Base run locally in FP32 on CPU with two Torch threads, Torch 2.9.1 and Transformers 5.5.4. Each checkpoint runs at 128 and 512 prompt tokens. At each length, both paths start with the same saved prefix, apply eight fixed-norm rank-one edits to a recurrent head, replay the final eight prompt tokens, and make two greedy decisions. Each pair runs twice in alternating order. The native baseline uses the borrowed fork and standard attention, including its usual concatenation on append.

The timers include the fork and both forwards and exclude prefix prefill and the dense reconstruction used for the audit. Memory is measured as unique persistent buffer bytes owned by the candidate batch after the second decision, excluding the source cache held by both paths. The experiment does not measure peak allocation or process memory. Eligibility requires two identical token decisions per candidate and maximum absolute errors of at most 0.002 in logits and logical cache state.

All 64 candidate comparisons matched both token decisions. The largest absolute logit difference was 0.0000182, and the largest absolute cache difference was 0.0000215. The saved source cache was unchanged in every run.

| Checkpoint | Prompt tokens | Native cache | Shared-prefix cache | Native time, both runs | Shared-prefix time, both runs |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.8B | 128 | 181.69 MiB | 159.19 MiB | 2.96 s, 15.73 s | 1.95 s, 3.46 s |
| 0.8B | 512 | 253.69 MiB | 159.19 MiB | 4.80 s, 2.35 s | 4.61 s, 3.92 s |
| 2B | 128 | 181.69 MiB | 159.19 MiB | 7.31 s, 8.15 s | 9.21 s, 7.96 s |
| 2B | 512 | 253.69 MiB | 159.19 MiB | 7.66 s, 7.81 s | 8.09 s, 7.90 s |

At 512 tokens the candidate batch owned 94.50 MiB less persistent cache, a 37.3% reduction on both checkpoints. Its attention-specific allocation dropped from 96.19 MiB to 1.69 MiB. The other 157.50 MiB held private recurrent and convolution buffers. CPU latency varied, and both 2B runs at 512 tokens were slower with shared-prefix attention. These timings are insufficient to establish a speedup.

The prototype uses a scoped dispatch override and requires exclusive eager execution with the pinned Qwen interface. The benchmark covers controlled equal-length text batches and two decisions. Separate tests cover boolean and additive attention masks. Quantized checkpoints, GPU kernels and long generations remain unmeasured.

## Reproduce

From `visuaml-client/voxel-replay`, run the following with the appropriate local Hugging Face snapshot path and output filename for each checkpoint.

```text
uv run --project ../.. --locked --group research python tools/bench_qwen_segmented_attention.py <snapshot> <receipt.json>
```

The [0.8B receipt](../../visuaml-client/voxel-replay/evidence/local-qwen-segmented-attention-08b.json) and [2B receipt](../../visuaml-client/voxel-replay/evidence/local-qwen-segmented-attention-2b.json) record the revisions, code hashes, timings, allocated bytes and numerical comparisons. MLIndex exposes the experiments under `qwen-segmented-attention`.
