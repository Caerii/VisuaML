# Compile fixed-stream reads of Qwen recurrent memory

Qwen3.5's gated delta memory holds a matrix. Each token decays the old
matrix and writes along a key direction. For fixed keys, values, decay
and write strengths, each transition is affine in the incoming memory.
This experiment compiles **selected reads** into an affine function of that
incoming memory. It evaluates new starting states and rank-one edits
without reconstructing the intervening memory matrices. The computation
uses the gated delta transition described by Yang, Kautz and Hatamizadeh.
[Gated Delta Networks](https://arxiv.org/abs/2412.06464)

## How a read becomes a program

For memory `S`, effective key `k`, value `v`, decay `a`, and write strength
`b`, the update is `S' = a (I - b k kᵀ) S + b k vᵀ`. To read `qᵀ S'`, carry
the query backwards as `a (qᵀ - b (qᵀk) kᵀ)` and accumulate the value offset
`b (qᵀk) vᵀ`. Repeating this gives the selected read as `L S + bias`.
For an edit `u wᵀ`, the change is `(L u) wᵀ`. This is the same size as the
requested read output and can be evaluated without constructing the edit
matrix. Lean checks the scalar-coordinate rewrite, affine composition,
and the zero-overlap condition for an unchanged protected read.

A target read row's projection onto the orthogonal complement of the
protected rows gives the best protected key direction at a fixed
rank-one dose, provided that projection is nonzero. If the row has
already lost its dependence on incoming memory, the experiment records
insufficient influence. Selecting a direction does not make lost influence
available again.

## Experimental design

Two fixed 32-token inputs were run through each local checkpoint, using
layers 0, 8, and 16 and heads 0 and 7. The full 32-token read program
measured dependence on the initial memory. The edit study used the memory
after token 24, compiled the final eight writes, and observed six reads
within that suffix. Both edit arms had Frobenius norm 0.25. Three reads
were protected, the final read was targeted, and two intermediate reads
were held out from the edit design.

The program was compared with normal prefill and with the independent
Transformers FP32 recurrent kernel on actual and perturbed incoming
memory. The matched live intervention replaced the prefix and suffix
kernel calls at layer 8 head 7 and injected only the protected edit. Its
sham used the same split with zero edit. Downstream layers then ran
normally. The audit predicts the selected recurrent-head reads, which are
measured before the downstream network's output computation.

The timing baseline carries rank-one factors forward through the writes.
It already avoids forming dense counterfactual memory states. Both
implementations materialize the same selected read shifts. Times cover a
local CPU with one OpenBLAS thread and exclude model loading and operand
capture, which both methods need. Reported total time charges the program's
compilation once per fixed operand stream.

## Results

All **24 head-and-prompt cases** passed the read audit. The worst absolute
error was `6.84e-9` against independent FP32 replay with varied incoming
memory and `1.71e-8` against actual prefill. Five of 24 cases had target
influence below the effect floor for an edit to the initial memory. Four
of 24 still fell below the matched-dose floor for protected editing at
token 24. The latter screen also requires an available direction after
the protection constraints.

| Checkpoint | Recent edits admitted | Median target gain retained at equal dose | Median peak shift on protected reads | Median peak shift on the two other reads |
|---|---:|---:|---:|---:|
| Qwen3.5-0.8B Base | 10/12 | 27.20% | 1.58e-9 | 0.00124 |
| Qwen3.5-2B Base | 10/12 | 23.24% | 1.15e-9 | 0.00151 |

The corresponding unconstrained edits moved the protected reads by median
peak norms of 0.01994 and 0.02081. The protection cost is substantial.
Most of the direction that maximizes the target read also moves the
earlier protected reads. The remaining shift on the two held-out reads
shows how narrowly the constraint applies.

Across four live interventions, the largest prediction error at the
selected head reads was `2.92e-10`. The protected reads moved by no more
than `5.0e-10` in vector norm. Total variation in the final next-token
distribution ranged from 0.025 to 0.154. One intervention changed the
top token. Comparing the zero-edit split against ordinary prefill gave
total variation below `9e-7` in all four cases. These are local
interventions on selected reads and two prompts per checkpoint.

| Edits per batch | Median speedup after compiling | Median speedup including compilation over 20 batches |
|---:|---:|---:|
| 1 | 7.67× | 4.16× |
| 32 | 3.59× | 3.05× |
| 256 | 1.64× | 1.62× |

The speedup concerns replaying candidate memory edits on a shared operand
stream. The computation still writes the selected read-shift outputs, and
the benefit shrinks when the batch of edits becomes large. End-to-end
autoregressive token latency is outside this timing study.

## Reproduce

Use the locked research environment from `visuaml-client/voxel-replay`,
with the two original checkpoint snapshots available locally.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:HF_HUB_OFFLINE = '1'
uv run --project ../.. --locked --group research python tools/bench_qwen_delta_read_program.py <snapshot-path> <output.json>
lean proofs/DeltaReadProgram.lean
```

[0.8B receipt](../../visuaml-client/voxel-replay/evidence/local-qwen-delta-read-program-08b.json) ·
[2B receipt](../../visuaml-client/voxel-replay/evidence/local-qwen-delta-read-program-2b.json)
