# Share early decoder state within each token history

The [previous replay](QWEN_SHARED_TRUNK.md) ran layers before a recurrent edit once while all candidates consumed the same tokens. The first disagreement expanded every candidate to a separate copy. This implementation keeps one upstream copy per distinct history and adds rows only when a group splits.

The key for each group is its parent history and the tokens appended in the current call. Candidates start from the same upstream state. If their parents agree and their next tokens agree, the earlier deterministic layers give them the same outputs and updated states. The implementation can therefore evaluate each group once and expand its hidden activations at the edited layer. This reasoning applies repeatedly as groups split. Two groups can take different paths and later consume the same token. Their prior states can still differ, so the implementation keeps those groups separate.

For a batch of width \(B\) with \(G\) histories, the early layers need \(G\) rather than \(B\) rows. If their persistent per-row state costs \(S\) bytes and edited and downstream layers cost \(D\) bytes per candidate, the batch owns \(GS+BD\) bytes, plus group metadata. Both \(S\) and \(D\) include private attention tails and the other saved layer states. The original shared prefix is accounted for separately. Refinement gathers parent rows when a group splits, which can temporarily allocate both old and new buffers.

## Benchmark

Both local Qwen3.5 Base checkpoints run with eight rank-one edits at layer 20 of a 256-token prompt. The continuation is intentionally controlled. Eight candidates see the same final eight prompt tokens, split into two interleaved groups on the first continuation token, all consume the same token next, split into four groups, then fully diverge. The expected history counts are 1, 2, 2, 4 and 8. This checks that equal current tokens never undo earlier divergence.

Both paths use the same shared attention prefix and the same candidate tokens at every step. Each execution order runs once, on eager CPU FP32 with two Torch threads. The audit compares the top token, full logits and the logical cache for each candidate after every step. Time covers each forward and cache bookkeeping. It excludes audit copies, though the intervening audits can affect runtime conditions. Buffer counts exclude model weights, source cache, audit snapshots and temporaries.

| Step | Distinct histories | Previous cache | Grouped cache |
| --- | ---: | ---: | ---: |
| Shared cue | 1 | 43.06 MiB | 43.06 MiB |
| First split | 2 | 159.19 MiB | 59.70 MiB |
| Same token after the split | 2 | 159.38 MiB | 59.77 MiB |
| Second split | 4 | 159.56 MiB | 93.08 MiB |
| Full divergence | 8 | 159.75 MiB | 159.75 MiB |

Both checkpoints had the same buffer counts. All 160 candidate-step comparisons matched the top token. The maximum absolute errors were 0.0000139 for logits and 0.0000229 for logical cache tensors. Both source caches remained unchanged.

The 2B checkpoint took 8.01 s and 7.78 s with the previous path, versus 7.19 s and 7.14 s with grouped replay. The 0.8B timings were 5.07 s and 4.40 s versus 4.21 s and 4.53 s. The memory savings reproduced in all runs. Timing gains varied by model and execution order.

This prototype assumes unmasked, equal-length text inputs with automatic positions. It measures the controlled split schedule over five forwards. Consequences for long generation and natural branching distributions require separate measurement.

## Reproduce

From `visuaml-client/voxel-replay`, pass the pinned local model snapshot and receipt output path.

```text
uv run --project ../.. --locked --group research python tools/bench_qwen_grouped_trunk.py <snapshot> <receipt.json>
```

[0.8B receipt](../../visuaml-client/voxel-replay/evidence/local-qwen-grouped-trunk-08b.json) · [2B receipt](../../visuaml-client/voxel-replay/evidence/local-qwen-grouped-trunk-2b.json)
