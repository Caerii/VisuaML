# Can one downstream backward pass protect a Qwen memory edit?

A frozen guard bank is nearly free to apply, but its value directions
transferred weakly between prompts. This study compares the bank with
prompt-specific guards that spend one backward pass, and with a guard
that spends four. Each guard tries to change the same local read with
an equal-norm rank-one edit while preserving nearby output decisions.

## An independent screen and matched counterfactuals

Eight new prompts were screened using only clean next-token margins.
For each checkpoint, the two prompts with the tightest minimum margin
and the two with the widest minimum margin entered the edit study.
The screen considered the first two predictions, where the second
follows the clean first greedy token. No edited logit entered the
screen or the choice of which row to differentiate.

The edit uses a fixed key to protect three earlier recurrent reads.
Every arm has the same edit norm and scalar response at the targeted
read. The first-token method differentiates the margin over the nearest
rival at the first position. The tight-margin method uses that same
gradient when the first decision is tighter, and otherwise takes the
nearest-rival gradient at the second position. The weighted method
averages the four margins before differentiation, with inverse-margin
weights and a 0.25-logit floor. A separate audit checks that its one
gradient equals the weighted sum of the four individually differentiated
rows. The four-gradient guard projects off both nearest rivals at both
positions. The frozen bank is loaded from the previous checkpoint-bound
study with no refit.

## Behavioral test

Every arm gets the same fixed prefill. After the edit, each arm uses
its own cache and its own generated tokens for six greedy steps. The
stock model with the native kernel is replayed as a sham control.
A separate forced run uses the sham token path to compare probabilities
at common histories and to measure whether the first two predictions
pass a native token check. The rest of the six-token rollout measures
how much protection that short check actually carries forward.

Timing reports the shared differentiable forward, the separate backward
passes, and the actual weighted backward pass on the same graph. The
reported one-versus-four cost comparison covers downstream planning.
Native candidate evaluation and token generation are outside that cost
ratio.

## Results

All eight screened cases were audited. The split sham agreed with the
stock model's full greedy sequence in every case. All compared edits
matched the planned scalar target within `1.68e-9`, and the worst
compiled read error was `8.70e-10`.

| Guard | First two tokens matched | Full six-token matches | Total length of shared greedy prefixes | Median fitted margin RMS |
|---|---:|---:|---:|---:|
| Local only | 5/8 | 1/8 | 19 | 0.283 |
| Frozen bank | 6/8 | 1/8 | 22 | 0.334 |
| One pass on the first decision | 6/8 | 1/8 | 24 | 0.215 |
| One pass on the tightest decision | 7/8 | 1/8 | 25 | 0.327 |
| One pass on weighted margins | 8/8 | 2/8 | 31 | 0.308 |
| Four fresh gradients | 7/8 | 2/8 | 26 | 0.136 |

The weighted guard lengthened three prefixes and tied the other five
relative to the local-only edit. The four-gradient guard also lengthened
three but shortened one. It reduced fitted margin drift more strongly.
One late decision can dominate the prefix count, so this small cohort
gives separate measures of margin drift and greedy behavior.

The weighted backward pass agreed with the sum of separately computed
derivatives within `1.80e-6`. Its median predicted weighted margin
change had magnitude `1.38e-7`, whereas the median native change had
magnitude **0.150** at the full edit dose. Zeroing the weighted
first derivative leaves both individual contrasts and finite-dose
movement free to change.

Including the shared differentiable forward, CPU planning took a
median of **2.72 seconds for the weighted pass** and **6.86 seconds for
four separate passes**. The backward portions took 1.07 and 5.20 seconds
in the median. These measurements come from shared-graph runs with
all comparators present.

In a retrospective check, accepting the local edit when both native
prefix tokens matched and trying the weighted edit otherwise would
have used a backward pass on only three of eight prompts. All eight
proposed edits would have passed the two-position check, with the same
31 total shared tokens as unconditional weighted planning. Six still
diverged later. This replay counts backward passes and native gate
outcomes. The cost of running the verification cascade end to end
remains unmeasured.

## Reproduce

Run from `visuaml-client/voxel-replay` with the locked research
environment, the local checkpoint snapshots, and the corresponding
saved bank receipt.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:HF_HUB_OFFLINE = '1'
uv run --project ../.. --locked --group research python tools/bench_qwen_one_pass_guards.py <snapshot> <bank-receipt.json> <output.json>
```

[0.8B receipt](../../visuaml-client/voxel-replay/evidence/local-qwen-one-pass-guards-08b.json) ·
[2B receipt](../../visuaml-client/voxel-replay/evidence/local-qwen-one-pass-guards-2b.json) ·
[Frozen guard bank results](QWEN_GUARD_BANK.md)
