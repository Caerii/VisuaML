# Compose Qwen memory-read protections with downstream logit guards

A rank-one memory edit has two factors. The key factor controls when the
edit appears in the head's reads. The value factor controls the direction
of that change. The compiled read program gives each suffix read shift as
`(L u) wᵀ`, where `u` and `w` are the key and value factors. Contracting
the downstream read gradient through this expression gives an output
sensitivity to either factor with the other held fixed. This keeps the
optimization in a one-factor vector space while using real gradients
through the rest of the model.

## What the experiment protects

The experiment edited layer 8 head 7 after token 24 on four new prompts
per checkpoint. The first eight suffix writes were fixed by the prompt.
The key direction preserved three early recurrent reads and maximized
the final read's change along a predeclared, seeded value vector. The
downstream plan also used gradients of the clean winning logit's margins
over its three nearest rivals. Those three rivals were selected before any
edit was executed.

The key-side guard holds the desired value direction fixed and projects
the key off the margin gradients as well as the early read rows. The
value-side guard keeps the locally protected key fixed and rotates the
value direction off the margin gradients. With the value-side guard,
the target is the scalar projection of the final read on the original
value vector. Its retained gain is the cosine between the chosen and
original value factors. The vector-valued final read can rotate.

Each value-guarded edit was compared with a smaller local-only edit that
matched the projected target gain, and a random rotation that matched both
that gain and the full edit norm. The replay kept a zero-edit control,
an equal-dose local-only control, and the key-side guard. A centered
finite difference checked the pulled-back gradients in the local
direction. For each checkpoint, actual native outputs from the edited
model audited the first-token margins and two additional forced
continuation positions. The forced continuation uses the sham's greedy
tokens and gives each arm the same future input.

## Results

All eight prompts supported a value-side edit above the effect floor.
The key-side guard retained **26.38%** of the local target gain in the
median and fell below the effect floor in four cases. The value-side
guard retained **98.87%** in the median. It matched both controls on
the realized target scalar to within `1.40e-10`. Across live runs the
largest vector change at a protected recurrent read was `3.77e-9`,
and the worst elementwise discrepancy from a compiled read shift was
`9.47e-10`.

| Edit arm | Median peak change in the three fitted margins | Median first-token total variation | Median mean total variation on the two later positions |
|---|---:|---:|---:|
| Local guard, equal dose | 0.603 | 0.143 | 0.085 |
| Local guard, matched target scalar | 0.597 | 0.141 | 0.084 |
| Random rotation, matched target scalar and dose | 0.618 | 0.147 | 0.089 |
| Downstream guard on key factor, equal dose | 0.087 | 0.041 | 0.037 |
| Downstream guard on value factor, equal dose | 0.305 | 0.091 | 0.069 |

The value-side guard improved both fitted-margin drift and first-token
total variation in all eight cases against each matched control.
The clean first-token winner was preserved by every arm. On the two
forced continuation positions, value-side total variation was lower
on average in only four of eight prompts against the local matched-gain
control and three of eight against the matched rotation. The lowest
key-side drift came with a substantially smaller target edit.

The first-order value-guard residual on fitted margins was below
`6e-16` in the projected model. Its live drift at dose 0.25 remained
large enough to measure, even though the compiled head reads matched
native execution. The centered finite-difference check at dose 0.01
put the largest directional slope discrepancy at 0.00290 logit units
per unit of edit norm. The observed finite-dose leakage therefore
belongs to the downstream response, beyond the affine read transport.
Per-prompt planning took a median 6.71 seconds on the local CPU and
included the three downstream backward passes. The experiment assesses
per-prompt planning and teacher-forced continuation, with new prompts
relative to the previous two-checkpoint audit.

## Reproduce

Run from `visuaml-client/voxel-replay` with the locked research environment
and local copies of the two Qwen3.5 Base checkpoints.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:HF_HUB_OFFLINE = '1'
uv run --project ../.. --locked --group research python tools/bench_qwen_delta_downstream_guards.py <snapshot-path> <output.json>
lean proofs/DeltaReadProgram.lean
```

[0.8B receipt](../../visuaml-client/voxel-replay/evidence/local-qwen-delta-downstream-guards-08b.json) ·
[2B receipt](../../visuaml-client/voxel-replay/evidence/local-qwen-delta-downstream-guards-2b.json) ·
[Fixed-stream Qwen read programs](QWEN_DELTA_READ_PROGRAM.md)
