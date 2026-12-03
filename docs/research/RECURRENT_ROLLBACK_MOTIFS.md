# When a recurrent edit can be undone

The [native Qwen trial](QWEN_SEQUENTIAL_BOUNDARY.md) restored an old
answer by resetting specific cache locations. Other state still carried
a trace of the edit. Here the question is whether we can predict the
trace and choose a direction that leaves less of it while making the
same immediate change.

## Exact state and observed behavior

Let the state consist of an editable port and the rest of memory. An
edit $Pd$ writes coordinates of $d$ through the port $P$. Apply the
same input sequence to both states, with transition $F$. At the end,
overwrite the editable coordinates with their values from the clean
trajectory. The remaining difference is

$$
Q\bigl(F(s+Pd)-F(s)\bigr),
$$

where $Q$ is the projection onto the untouched coordinates. Lean
checks that the result equals the clean state exactly when those
untouched coordinates agree. For one step, exact reset for every input
and port replacement is equivalent to the untouched output depending
only on the untouched input. The property composes along a fixed
sequence of such steps. A given longer sequence may also cancel an
earlier trace. [Partial reset proof](../../visuaml-client/voxel-replay/proofs/PartialReset.lean)

The readout can be insensitive to some surviving differences. For an
affine interlude with linear part $A$, and affine readouts over a
fixed subsequent path with linear part $O$, the exact output trace is
$Kd$, where $K=OQAP$. This uses the idea of observability through a
sequence of readouts. [Hermann and Krener](https://www.math.ucdavis.edu/~krener/1-25/10.IEEETAC77.pdf)

For a target gain $a^\mathsf{T}d=g$ and write budget $\|d\|_2\leq B$,
the exact criterion for zero observed leakage in that affine case is

$$
|g|\leq B\,\|\operatorname{proj}_{\ker K} a\|_2.
$$

Any invisible edit lies in $\ker K$, so Cauchy–Schwarz bounds the gain
by the projected target norm. A write along that projection attains the
bound. Replacing $K$ by $QAP$ gives the stronger whole-state criterion.
This is a spectral question about how the target overlaps the zero or
small singular-value directions of the relevant transfer operator.
For nonlinear networks the experiment uses the derivative at the clean
state and checks the actual finite edit. The derivative describes an
input sequence and a readout family.

## Local experiment

Fit a tanh RNN, GRU, and LSTM with 12 hidden units each, using three
seeds per architecture on a shared three-variable dynamical prediction
task. Train on generated input sequences and check prediction error on
new sequences. Every fitted checkpoint sees the same 32 fresh episodes
for its seed, with two edit strengths and a four-coordinate port in
the hidden vector. The LSTM cell vector is among the untouched state.

The aligned edit changes the first readout using the minimum-norm
direction. The state-aware edit reduces predicted surviving state.
The behavior-aware edit reduces predicted deviations in both readouts
at reset and for three planned later steps. The two derivative-based
arms solve a ridge problem in the four write coordinates. If the
solution exceeds the write budget, it is moved toward the aligned
edit until it fits the cap. Every arm makes the same immediate change
to the first readout and respects a cap of 1.5 times the minimum norm.
The second readout at the time of the write is measured separately.

Each edit is scored with its planned inputs, with a new sequence after
the reset, and with a different interlude as well. Both unseen tests
draw at a higher input scale than the planned sequence. They use the
same write, without access to these new inputs during its design.

All nine fitted models reach 4.4%–9.1% relative validation RMSE on the
prediction task. The table reports the median within-episode ratio of
output trace norm to the aligned edit, followed by wins out of 288
episodes at each dose. An episode includes four two-channel readouts
after reset. The three architectures share the teacher and data recipe.

| Edit strength | Test inputs | State-aware | Behavior-aware |
| --- | --- | ---: | ---: |
| Lower | Planned | 0.458 · 281/288 | 0.291 · 288/288 |
| Lower | New sequence after reset | 0.456 · 282/288 | 0.294 · 288/288 |
| Lower | New interlude and later sequence | 0.763 · 188/288 | 0.728 · 196/288 |
| Higher | Planned | 0.522 · 276/288 | 0.396 · 278/288 |
| Higher | New sequence after reset | 0.512 · 275/288 | 0.404 · 278/288 |
| Higher | New interlude and later sequence | 0.761 · 193/288 | 0.736 · 203/288 |

At the lower strength and planned interlude, the median surviving
state norm was 0.515 of aligned for state-aware and 0.562 for
behavior-aware. Behavior-aware still removed more of the visible
trace. On the higher-strength test, the behavior predicted on the
planned path could understate the actual residual by up to about 41×
across arms. Treat the derivative as a proposal rather than a bound.
The median immediate disturbance to the second readout rose from
0.121 for aligned to 0.177 for state-aware and 0.225 for behavior-aware
at the higher strength. A good reset can come at the cost of worse
behavior while the write is live.

## Protect an output during the write

For the follow-up, constrain the edit to the nullspace of the second
readout on the write port. Within this space, keep the same target
gain and cap the write at 1.5 times the new minimum feasible norm.
Compare the minimum-norm guarded edit, a guarded fit for a single
future, and a guarded fit stacking the response derivatives of four
independently sampled possible futures. Each model uses 24 new
histories with three independently drawn test sequences per history.
These sequences perturb both the interlude and what follows it and
use higher input amplitudes than the design samples.

| Architecture | Single planned path | Four planned paths | Four paths beat single |
| --- | ---: | ---: | ---: |
| Tanh RNN | 0.767 · 163/216 | 0.753 · 164/216 | 109/216 |
| GRU | 0.919 · 122/216 | 0.812 · 139/216 | 129/216 |
| LSTM | 0.739 · 149/216 | 0.668 · 162/216 | 124/216 |
| All | 0.816 · 434/648 | 0.748 · 465/648 | 362/648 |

Ratios and wins are against the guarded minimum-norm edit, except
in the last column. The maximum observed immediate guard deviation
was $3.33\times10^{-16}$. Relative to the single-path fit, the four-path
fit had a median unseen ratio of 0.977. It improved median worst-case
residue over the three sampled futures from 0.830 to 0.733 of aligned.
Time to propose rose from 9.09 ms to 37.02 ms on the local CPU. A known
path favors the single-path objective. Extra probes bought a modest
reduction on unseen paths, with larger benefits in the sampled worst
case and the largest relative median improvements for the GRU and
LSTM families. Counts describe paired tests on nine checkpoints, with
three test sequences clustered within each follow-up history.

Both protocols have source records in the motif index under
`recurrent-partial-reset`. These records distinguish measured
immediate side effects from the guarded follow-up and include unseen
interludes. They support comparing writable ports and predicted
readout residue, with exact state restoration scoped to the theorem's
closure condition. Training for that condition, learning it cheaply
from accumulated edits, and extending it to naturalistic queries and
frozen language models are separate empirical questions.

## Reproduction

From `visuaml-client/voxel-replay`, run the following with the existing
Torch research environment. The test uses CPU and a deterministic set of
training and test seeds. Timing depends on the host. The baseline runner
is pinned at `2276032`, and the guarded runner and Lean proof at `e3f1223`.

```powershell
python tools/evaluate_rollback_motifs.py evidence/recurrent-rollback-motifs.json
python tools/evaluate_guarded_rollback.py evidence/guarded-recurrent-rollback.json
lean proofs/PartialReset.lean
```

[Baseline receipt](../../visuaml-client/voxel-replay/evidence/recurrent-rollback-motifs.json) ·
[Guarded receipt](../../visuaml-client/voxel-replay/evidence/guarded-recurrent-rollback.json) ·
[Motif index](../../visuaml-client/voxel-replay/tools/motif_index.py)
