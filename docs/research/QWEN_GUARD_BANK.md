# Reuse downstream memory guards on new Qwen prompts

Fitting a new downstream guard for every edit requires backward passes
through the rest of the model. This experiment asks whether the sensitive
value directions recur across prompts. A bank fitted on three prompts is
frozen and used on four separate prompts for each of two Qwen3.5 Base
checkpoints. The saved basis is bound to the checkpoint revision,
layer 8, head 7, and value coordinate system.

## Build the bank

At each fitting prompt, start with a key direction that protects three
local recurrent reads while moving the last read of the edit window.
Differentiate the clean winner's two nearest-rival margins at each of two
prediction positions. The second position follows the first greedy token
from the clean model. The read program contracts each downstream gradient
into the value factor of the edit. Normalize the twelve gradient rows
and take their top four right singular vectors. This estimates a
shared value-space subspace with equal weight per nonzero gradient row.

At evaluation time the bank sees the new prompt's read program and the
chosen local key direction. It projects the value edit using the saved
rows. Its plan and admissible cosine are determined before obtaining
any fresh downstream gradients for that prompt. The fresh gradients
build a separate per-prompt comparator and measure how much gradient
energy lies inside the frozen bank. For held-out gradient rows `G`
and orthonormal bank rows `U`, the fraction is the squared Frobenius
norm of `G Uᵀ` divided by the squared Frobenius norm of `G`.

The controls are the local-only guard, a rank-four random bank, and
the per-prompt gradient guard when feasible. Unit value norm and the
same scalar projection on the reference value keep the edit dose
and target-read effect matched. The projected target effect is the
same scalar across arms, while the direction of the target read vector
can vary. Every arm keeps the same local key factor.

## Verify native generation

The experiment injects the edit during native prefill, then advances
each arm's own generated tokens through its own cache for six greedy
steps. Report the first divergent token and compare probabilities while
input histories are shared. As a separate check, force every arm along
the sham's token path and measure total variation there. A stock model
run without the split checks whether the zero-edit sham itself changes
generation. The compiled head read, stored dose and realized scalar
target are audited during prefill.

The row-bank component is transferable across test prompts of the
**same** checkpoint and site. Each checkpoint gets its own fit. The
primary prospective question is whether this cheaper guard matches
the fresh-gradient comparator in behavior, as well as whether it
captures held-out gradient energy above the random baseline.

## Results

| Policy | Cases | Full six-token matches | Median shared prefix | Median forced first-token TV | Median mean forced TV at positions 3–6 |
|---|---:|---:|---:|---:|---:|
| Local-only guard | 8 | 2 | 3 | 0.182 | 0.148 |
| Random rank-four guard bank | 8 | 2 | 2.5 | 0.199 | 0.147 |
| Fitted rank-four guard bank | 8 | 2 | 2.5 | 0.204 | 0.149 |
| Fresh per-prompt guard | 7 | 3 | 3 | 0.130 | 0.130 |

The fitted bank captured a median **5.58%** of held-out gradient energy,
compared with **3.19%** for the random bank. Its four directions captured
59.4% and 67.7% of the squared singular values of the normalized fit
rows on the two checkpoints. The held-out audit uses the gradients'
native magnitudes. These results show limited overlap on the new
prompts despite substantial compression of the fit rows.

Compared with the local-only guard, the fitted bank produced the same
greedy prefix in seven cases and a shorter prefix in one. The fresh
guard lengthened one prefix and tied the other six on the seven cases
where it could match the requested gain. The fresh guard was infeasible
at that gain on the remaining case. All eight stock controls agreed
with the split sham's greedy tokens. The forced-path diagnostic located
the same first divergence as live greedy decoding for all 31 evaluated
edits. The largest compiled read discrepancy was `9.53e-10`, and the
largest target scalar mismatch was `2.76e-9`.

The offline fits took 15.97 and 33.76 seconds on the local CPU. The
three static projections together took a median of 0.49 ms per prompt,
in addition to the shared 1.59-second median plan from the prompt
prefill. Fresh downstream differentiation took a median of 7.43
seconds per prompt. The speed gain applies to the planning operation.
In this cohort, that cheaper operation failed to reproduce the fresh
guard's behavioral improvement.

## Reproduce

Run from `visuaml-client/voxel-replay` with the locked research
environment and local Qwen3.5 Base snapshots.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:HF_HUB_OFFLINE = '1'
uv run --project ../.. --locked --group research python tools/bench_qwen_guard_bank.py <snapshot-path> <output.json>
```

[0.8B saved bank and receipt](../../visuaml-client/voxel-replay/evidence/local-qwen-guard-bank-08b.json) ·
[2B saved bank and receipt](../../visuaml-client/voxel-replay/evidence/local-qwen-guard-bank-2b.json) ·
[Per-prompt continuation correction](QWEN_GUARD_REFINEMENT.md)
