# Share immutable cache state across Qwen counterfactuals

A counterfactual edit needs its own mutable decoder state. It can still
borrow the parts of a saved prefix that the model reads and later replaces.
For the pinned eager Qwen3.5 implementation, dynamic attention keys and
values grow by assigning fresh concatenations. Linear-attention
convolution buffers are written in place. The eager recurrent kernels
return new recurrent states after an append.

The selective fork gives each branch private convolution buffers and
copies the recurrent layer being edited. Other recurrent tensors are
borrowed until the branch assigns its new state. Attention prefixes are
borrowed until append assigns new keys and values. The saved prefix is
held immutable during replay. The fork targets initialized, non-offloaded
dynamic caches in Transformers 5.5.4 and the eager append path.

The fork's initial allocation is tied to the convolution buffers and
the edited recurrent layer. It stays independent of prompt length.
When a branch appends tokens, native attention still concatenates its
keys and values with the borrowed history. The byte count below
measures the initial fork allocation.

## What is measured

Both local Qwen3.5 Base checkpoints replay opposite rank-one edits at
total prompt lengths 32, 128, and 512. Each candidate appends the last
eight prompt tokens and generates three greedy tokens. For each
checkpoint and length, the benchmark compares full deep copies,
borrowing attention keys and values alone, and borrowing both attention
and untouched recurrent state. Those three routes use the same Torch
recurrent scan. A fourth route combines selective borrowing with the
existing warm block kernel. Cold edited prefills provide a separate
reference for the full prompt replay cost.

The benchmark times cache forking, suffix replay, and the greedy tail.
Owned bytes count tensor storage allocated by the fork before any
append. The readout also records prefix construction separately. Native
tests compare every cache tensor at the end of the suffix, then compare
greedy tokens and logits. The saved prefix is checked after both edit
branches, so equal results from two runs cannot hide a shared-state
write into the source.

## Results

| Checkpoint | Prompt tokens | Deep-copy allocation | Selective allocation | Median deep-copy fork | Median selective fork |
|---|---:|---:|---:|---:|---:|
| 0.8B | 32 | 20.25 MiB | 2.69 MiB | 9.59 ms | 1.42 ms |
| 0.8B | 128 | 22.50 MiB | 2.69 MiB | 10.84 ms | 1.43 ms |
| 0.8B | 512 | 31.50 MiB | 2.69 MiB | 13.63 ms | 1.51 ms |
| 2B | 32 | 20.25 MiB | 2.69 MiB | 8.47 ms | 1.37 ms |
| 2B | 128 | 22.50 MiB | 2.69 MiB | 10.12 ms | 1.68 ms |
| 2B | 512 | 31.50 MiB | 2.69 MiB | 14.65 ms | 1.50 ms |

Borrowing only the attention tensors left **19.69 MiB** of allocation
per fork on both checkpoints. Borrowing untouched recurrent tensors
removed most of that remaining copy. All 36 selective recurrent-scan
trials matched the deep-copy reference bit for bit in suffix cache
tensors and subsequent logits. The saved prefix stayed unchanged in
all six checkpoint-and-length cases.

The block kernel preserved all tested greedy tokens and introduced
a maximum logit difference of `1.34e-5` relative to the recurrent scan.
The largest cache tensor difference was `2.20e-5`. All twelve cold edited
prefills also produced the reference greedy tokens.

Forking time was a small part of the candidate replay. At 512 tokens,
the 0.8B median warmed candidate took 1.13 seconds with selective
forking and 1.20 seconds with a deep copy. On 2B those times were
2.89 and 2.71 seconds. The much larger runtime saving came from
replaying only the suffix. Charging the measured prefix construction
and two median selective candidates gives **8.90 seconds** versus
**15.50 seconds** for two full edited prefills on 0.8B. The corresponding
2B figures are **20.10 and 32.09 seconds**. These are component-based
two-candidate estimates from the measured CPU paths. They include
three native greedy steps per candidate and exclude audit snapshots.

## Reproduce

Run from `visuaml-client/voxel-replay` with the locked research
environment and the corresponding local Qwen3.5 Base snapshot.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:HF_HUB_OFFLINE = '1'
uv run --project ../.. --locked --group research python tools/bench_qwen_cache_forks.py <snapshot> <output.json>
```

[0.8B receipt](../../visuaml-client/voxel-replay/evidence/local-qwen-cache-forks-08b.json) ·
[2B receipt](../../visuaml-client/voxel-replay/evidence/local-qwen-cache-forks-2b.json) ·
[End-to-end verification cascade](QWEN_GUARD_CASCADE.md)
