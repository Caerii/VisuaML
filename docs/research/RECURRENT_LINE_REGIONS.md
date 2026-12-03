# How recurrent rules produce regions over time

The [piecewise discovery study](PIECEWISE_MOTIF_DISCOVERY.md) asked where
one transition changes. A recurrent rollout asks a different question.
Which starting states will reach a transition boundary one or more
steps later? A small set of rules can induce many distinct affine maps
from the initial state to the final state.

## Exact composition on a line

Restrict the initial state to a line $s_0(t)=a_0t+b_0$ and fix a
sequence of scalar controls. The recurrent cell is an affine skip
path plus a linear combination of ReLU gates. On a region with
$s_i(t)=a_it+b_i$, the input to each gate is affine in $t$. Pull its
zero back to the initial line, split the region at any interior root,
then compute the new affine map between roots. A gate with zero slope
adds no interior split. At boundaries the neighboring values agree
because the cell is continuous. This is a specialized recurrent line
restriction, related to ExactLine for feedforward networks.
[Sotoudeh and Thakur](https://proceedings.neurips.cc/paper/2019/hash/908075ea2c025c335f4865f7db427062-Abstract.html)

Adjacent regions with identical **full-state** affine maps can merge.
Every shared future input then encounters the same state. Matching one
output is insufficient for this reduction when another state component
can affect a later gate. The backend tests include a hidden coordinate
whose effect on the first output appears one step later. Counts before
merging describe that step's gate subdivisions. They are distinct from
the number of complete historical gate traces.

With $g$ affine gates, each old interval has at most $g+1$ children.
The Lean development checks sign preservation for affine gates between
equal-sign endpoints in integer arithmetic and the generic expansion
bound $(g+1)^h$ from one region after $h$ steps. The compiler uses exact
rational arithmetic and raises an explicit error when a step exceeds
its region budget. The proof covers the algebra and expansion bound.
The Python compiler is checked independently by exact direct replay.
[Lean checks](../../visuaml-client/voxel-replay/proofs/RecurrentLineRegions.lean) ·
[Compiler](../../visuaml-client/backend/visuaml/compiler_lab/recurrent_line.py)

| One-gate recurrence | Result over 12 steps |
| --- | --- |
| Tent map | Doubled the region count each step, reaching 4,096 |
| Contracting hinge | Grew to three regions by step two and stayed there |
| Cancelled gate | Split into two gate regions at every step, with one full-state map after merging |

The fold is a constructed control for a known depth phenomenon. The
contracting control and cancelled gate explain two different reasons
why a rollout can retain a compact representation. At a budget of 63
regions the fold refused expansion at step six. [Telgarsky](https://proceedings.mlr.press/v49/telgarsky16)

## What the learned cells did

Fit eight recurrent cells of width two or four to either a controlled
folding teacher or a contracting teacher. The audit uses two initial
state lines and three control schedules, including shifted controls,
at horizon eight. The compiler matched direct rational replay at 1,680
checked points, including interval boundaries. Its largest deviation
from the equivalent FP64 Torch cell on the sampled rollouts was
$1.67\times10^{-16}$. The proof of the restriction concerns the
rational map obtained from the stored weights. The floating-point
comparison is a separate empirical check.

All 48 learned restrictions had one affine region. Across the four
folding checkpoints, held-out one-step RMSE was approximately 0.157 and
median eight-step RMSE per checkpoint ranged from 0.146 to 0.155. The
contracting checkpoints had about 0.024 one-step RMSE, with eight-step
medians between 0.018 and 0.021. Checking the model's exact map and
checking whether it reproduced the teacher answer different questions.

Repeated indexed queries on these one-region fits took about 1/52 of
the direct Python rational replay time at the median. Compilation took
2.67 ms median. The measured stage times imply a median crossover of
three exact queries on a fixed line and input schedule. The trial
compares equal rational arithmetic. It does not benchmark batched
Torch inference or establish the same crossover for expanding maps.

## Can gate placement restore the missing behavior?

Repeat the matched one-step training with three seeds and two widths
for each teacher. Keep the training batches and optimizer updates
paired. In one arm move every gate's bias so its plane passes through
the center of the training domain before learning. In a second arm do
that once after update 100, keeping the other parameters and optimizer
state. The fixed-gate control receives the teacher's actual gate and
learns the remaining parameters. This last arm uses information that
the other learners never receive. Record the active share of each gate
on fixed held-out data at each diagnostic update.

An inactive ReLU has zero local response to the gate parameters on
that input. An always-active gate behaves affinely on those inputs.
An observed lack of switching has both possibilities, so the diagnostic
records activation ranges and audits the full rollout map separately.
The relation between activation support and trainability is also studied
in prior work on ReLU initialization. [Shin and Karniadakis](https://arxiv.org/abs/1907.09696)

For each checkpoint, compile the same six held-out restrictions and
also compile the teacher's state map with its exact decimal coefficients.
Count a learned boundary as matched if a distinct teacher boundary is
within 1/64 of the initial-line parameter. The count compares boundary
locations of the full-state affine maps. It cannot establish that the
adjacent formulas or gate mechanisms match. One-step error and
eight-step teacher error are reported independently of region count.

| Teacher and arm | Median one-step RMSE | Median eight-step RMSE | Rollouts with a switch | Matched / teacher boundaries |
| --- | ---: | ---: | ---: | ---: |
| Folding, default | 0.15844 | 0.14627 | 6/36 | 490/2,940 |
| Folding, centered | 0.04915 | 0.08494 | 30/36 | 1,597/2,940 |
| Folding, recentered after 100 | 0.01893 | 0.07916 | 30/36 | 1,885/2,940 |
| Folding, fixed teacher gate | 0.03797 | 0.12228 | 36/36 | 1,140/2,940 |
| Contracting, default | 0.02414 | 0.01963 | 3/36 | 0/66 |
| Contracting, centered | 0.02396 | 0.01654 | 21/36 | 0/66 |
| Contracting, recentered after 100 | 0.02401 | 0.00827 | 25/36 | 13/66 |
| Contracting, fixed teacher gate | 0.01037 | 0.00509 | 36/36 | 45/66 |

The folding teacher's default switches came from one successful
checkpoint at the added seed. Others remained affine on these
rollouts. Recentering initially brought the gates back to roughly
half-active on the diagnostic set, and some gates fell silent again.
It recovered many more teacher boundaries on folding than the default,
while also producing 1,101 learned boundaries without a teacher match.
On the contracting teacher, the centered arm produced 60 learned
boundaries and none matched. The boundary count alone is easy to
improve without learning the right switching geometry. Counts are
clustered within six checkpoints per arm and include multiple schedules
and lines through each checkpoint.

The follow-up checked 23,146 exact replay points across 288 compiled
restrictions. The maximum discrepancy from FP64 native execution was
$1.29\times10^{-14}$. The ability to audit a model exactly carries a
different scope from its learned agreement with the teacher.

## Does the learned feature span contain the rule?

Freeze the default learners' gate rows from the first experiment and
refit the remaining one-step coefficients by rank-revealing least
squares on 48 new transitions. Compare with the same solve using only
affine features, or affine features plus the known teacher gate.
The known-gate arm receives the boundary explicitly.

| Teacher | Affine RMSE | Refit with frozen default gates | Refit with known gate |
| --- | ---: | ---: | ---: |
| Folding | 0.16332 | 0.16329 | $4.55\times10^{-16}$ |
| Contracting | 0.02475 | 0.02475 | $2.10\times10^{-16}$ |

Each default gate design still had rank four on the sampled inputs,
equal to the affine baseline. The known gate raised the rank to five.
These results separate two mechanisms in the controlled task. Refitting
the readout cannot compensate for the missing nonlinear feature in
these default checkpoints. With the teacher gate supplied, the
coefficient solve can recover the known one-step rule to numerical
precision. The still-imperfect fixed-gate results after matched Adam
updates show that supplying the feature and fitting it efficiently are
also separate. This oracle check supplies no method for finding an
unknown gate in a frozen large model.

MLIndex stores the constructed controls, the default trained cells,
the matched initialization interventions and the frozen-feature study
as 15 scoped records. Each record points to the source receipt and
retains its training or intervention conditions.

## Reproduction

From `visuaml-client/voxel-replay`, use the existing Torch environment
and make the backend importable. The compiler and primary runner were
frozen at `247acc3`. The matched gate interventions and Lean proof were
frozen at `c9d0882`.

```powershell
$env:PYTHONPATH=(Resolve-Path ../backend).Path
python tools/evaluate_recurrent_line_regions.py evidence/recurrent-line-regions.json
python tools/evaluate_recurrent_gate_learning.py evidence/recurrent-gate-learning.json
python tools/audit_recurrent_feature_solve.py evidence/recurrent-line-regions.json evidence/recurrent-feature-solve.json
lean proofs/RecurrentLineRegions.lean
```

[Exact rollout receipt](../../visuaml-client/voxel-replay/evidence/recurrent-line-regions.json) ·
[Gate intervention receipt](../../visuaml-client/voxel-replay/evidence/recurrent-gate-learning.json) ·
[Feature solve receipt](../../visuaml-client/voxel-replay/evidence/recurrent-feature-solve.json)
