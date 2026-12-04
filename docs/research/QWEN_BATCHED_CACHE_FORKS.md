# Batch Qwen memory edits over a shared prefix

A single saved prefix can feed several independent edit candidates.
The batched fork presents unchanged attention and recurrent tensors
as broadcast views. A broadcast view gives each candidate the same
historical tensor without allocating those rows repeatedly. Each
candidate still gets its own writable convolution buffers and its own
copy of the recurrent layer receiving the edit.

This extension uses the same pinned eager Qwen3.5 cache path as the
single-fork experiment. A prefix with one batch row may expand to the
number of requested edits. A prefix that already has multiple rows
accepts the same number of edit rows. The borrowed prefix remains
immutable during replay.

## Matched benchmark

The experiment tests both local Qwen3.5 Base checkpoints at 128 and
512 prompt tokens. Four or eight rank-one edits branch from the same
saved prefix. Each candidate appends the final eight prompt tokens,
chooses its next token, feeds that token back through its cache, and
makes a second greedy decision.

The serial route executes independent selective forks. The dense
batch directly allocates a copy of every prefix tensor for each
candidate. The borrowed batch presents the broadcast views and
allocates its writable buffers. Each route uses the same warmed
recurrent scan and ordinary one-token decoding. Two measured rounds
rotate method order. The serial measurements for four candidates are
the first four of the same eight-candidate serial runs.

Timing starts after the saved prefix has been built and includes
forking, suffix replay and both token decisions. Memory counters
measure owned cache storage before append and after the two decisions.
For serial replay, cumulative allocation and one-branch ownership
are recorded separately. The batched route's storage includes all
live rows. These measurements describe cache tensor storage at the
sampled points.

The audit compares the borrowed batch with the dense batch bit for
bit and replays every row serially. The second-token logit and cache
comparison with serial replay uses rows that chose the same first
token. The saved prefix is checked after every case.

## Results

| Checkpoint | Prompt tokens | Candidates | Serial forks | Dense batch | Borrowed batch |
|---|---:|---:|---:|---:|---:|
| 0.8B | 128 | 4 | 3.84 s | 2.67 s | 3.15 s |
| 0.8B | 128 | 8 | 7.47 s | 4.92 s | 4.21 s |
| 0.8B | 512 | 4 | 3.08 s | 2.06 s | 2.09 s |
| 0.8B | 512 | 8 | 6.50 s | 4.71 s | 3.44 s |
| 2B | 128 | 4 | 7.84 s | 4.28 s | 3.74 s |
| 2B | 128 | 8 | 16.68 s | 5.88 s | 5.78 s |
| 2B | 512 | 4 | 7.61 s | 4.00 s | 3.78 s |
| 2B | 512 | 8 | 14.77 s | 5.93 s | 5.31 s |

The timings are local CPU medians after prefix construction. With
eight candidates and a 512-token prompt, initial cache allocation
dropped from **252 MiB to 21.5 MiB** on both checkpoints. At that size,
the borrowed batch was **1.89× faster than serial** on 0.8B and
**2.78× faster** on 2B. The fastest choice between the two batch
layouts varied with the checkpoint and size.

All 96 candidate executions matched both serial token decisions.
Shared and dense batches agreed bit for bit in the checked logits
and cache tensors. The maximum difference between batched and serial
logits was `1.72e-5`, and the maximum cache tensor difference was
`7.90e-5`. Every saved prefix stayed unchanged.
The execution count includes the repeated timings and the overlap
between four-candidate and eight-candidate groups.

Both eight-candidate layouts owned **253.69 MiB** of cache storage
after the two decisions on the 512-token prompt. A single serial
branch owned 31.71 MiB at the same point. The borrowed batch cuts the
initial copy and shares one model call across candidates. Native
attention still materializes a history for each active candidate
during append.

## Reproduce

Run from `visuaml-client/voxel-replay` with the locked research
environment and either local Qwen3.5 Base snapshot.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:HF_HUB_OFFLINE = '1'
uv run --project ../.. --locked --group research python tools/bench_qwen_batched_cache_forks.py <snapshot> <output.json>
```

[0.8B receipt](../../visuaml-client/voxel-replay/evidence/local-qwen-batched-cache-forks-08b.json) ·
[2B receipt](../../visuaml-client/voxel-replay/evidence/local-qwen-batched-cache-forks-2b.json) ·
[Single-cache fork benchmark](QWEN_CACHE_FORKS.md)
