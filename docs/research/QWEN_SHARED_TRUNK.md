# Run the layers before a recurrent edit once

The [shared-prefix cache](QWEN_SEGMENTED_ATTENTION.md) kept the old attention history in one copy. Each candidate still ran every decoder block and stored its own recurrent and convolution buffers. This experiment delays that duplication until the layer where the edit first changes the computation.

If two candidates start with the same upstream cache and consume the same tokens at the same positions, every deterministic block before their first edit receives identical inputs. Its outputs and updated cache therefore agree. Induction applies across blocks and successive calls. We run the common blocks once and expand their final activation at the boundary where candidate-specific states begin. The edited layer and every later block execute at full batch width. If candidate input tokens diverge, this prototype materializes the earlier caches from the common history before consuming those tokens.

This is an exact computational dependency in real arithmetic. Different batch widths may change floating-point accumulation, so the local audit compares logits, decisions and the entire logical cache. The claim is about candidates with identical inputs and identical upstream state.

## Local comparison

The baseline is the existing batched segmented-attention path, with a separate recurrent and convolution cache for each candidate. Both paths share the original attention history. Qwen3.5-0.8B-Base and Qwen3.5-2B-Base run locally in eager CPU FP32 with two Torch threads. Starting from a 248-token prompt prefix, eight candidate edits replay an eight-token cue. In one case each edit is at layer 8, and in two cases each edit is at layer 20. Layer indices start at zero. The two layer 20 cases use the same edits. Greedy continuation measures normal reuse. The divergence control requires eight distinct continuation tokens so the expansion path must run. Each case runs twice with alternate ordering.

Timing includes the fork, cue and continuation. It excludes prompt prefill, receipt generation and numerical audit. Memory counts persistent buffers newly owned by the batch and excludes the immutable source cache, model weights and intermediate tensors. The implementation is scoped to the pinned Transformers interface, exclusive eager inference and equal-length unmasked text.

All 96 paired candidates matched the top token after both the cue and the continuation. The largest logit gap was 0.0000163 and the largest logical cache gap was 0.0000210. The source cache stayed unchanged.

| Edit and continuation | Baseline cache | Shared cache | 0.8B baseline → shared | 2B baseline → shared |
| --- | ---: | ---: | --- | --- |
| Layer 8, greedy | 159.19 MiB | 112.76 MiB | 2.60 → 2.35 s, 2.70 → 2.40 s | 5.10 → 4.16 s, 5.64 → 4.23 s |
| Layer 20, greedy | 159.19 MiB | 43.11 MiB | 23.86 → 1.20 s, 7.31 → 2.39 s | 5.17 → 2.84 s, 5.18 → 2.56 s |
| Layer 20, forced divergence | 159.19 MiB | 159.19 MiB | 3.01 → 1.97 s, 3.03 → 1.59 s | 5.08 → 3.86 s, 5.87 → 3.74 s |

At layer 20, the shared path owned 43.06 MiB immediately after the common cue. With one greedy continuation history it kept nearly all of the savings, using 72.9% less persistent cache than the segmented-attention baseline. The forced divergence consumed the same memory as the baseline after expansion but retained the computation saved during the cue. The observed 2B timing at layer 20 with a common continuation was 1.8–2.0× faster. The 0.8B baseline timings had a large spread, so we report the pairs and avoid a stable speedup estimate for that checkpoint.

## Where sharing can go further

A batch can have several groups of candidates that have consumed the same history. Store one earlier-layer state per group and split each group only when its members consume different tokens. Two groups can emit the same token after taking different paths and still carry different state. A grouped replay must preserve that distinction. [PagedAttention](https://arxiv.org/abs/2309.06180) uses a related copy-on-write idea for token attention histories. Here the proposed unit of sharing is the layer’s recurrent and convolution state as well as its attention history.

For a batch of width \(B\) with \(G\) upstream histories, each upstream layer with \(s\) bytes of persistent state per row saves \((B-G)s\) bytes, before counting group metadata. The first and last cases of this budget are measured here. Intermediate group counts, bookkeeping cost and longer rollout behavior remain open.

At the edited head, identical upstream activations give all branches the same gates and write operands. In that regime the difference between two recurrent states follows the linear part of the state update. A rank-one edit can remain in factor form for that head instead of requiring a new dense matrix per candidate. The existing [fixed-stream read program](QWEN_DELTA_READ_PROGRAM.md) supplies the exact arithmetic to test this optimization. Later layers can receive branch-specific operands, so their differences require separate evidence.

## Reproduce

From `visuaml-client/voxel-replay`, pass the local model snapshot and desired receipt file.

```text
uv run --project ../.. --locked --group research python tools/bench_qwen_shared_trunk.py <snapshot> <receipt.json>
```

[0.8B receipt](../../visuaml-client/voxel-replay/evidence/local-qwen-shared-trunk-08b.json) · [2B receipt](../../visuaml-client/voxel-replay/evidence/local-qwen-shared-trunk-2b.json)
