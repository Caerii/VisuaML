# Can a native Qwen edit leave less trace after an undo?

In the [native sequential test](QWEN_SEQUENTIAL_BOUNDARY.md), exact
restoration of the edited cache locations left changes in other
attention positions, recurrent matrices, and convolution states.
The [trained recurrent controls](RECURRENT_ROLLBACK_MOTIFS.md) found
directions with smaller visible traces at the same immediate gain.
This experiment tests whether a local score of that trace can choose
useful edit directions in a frozen language model.

## Intervention and controls

The model reads a notebook value, an independent archive value, and
a neutral text. A donor transcript differs in the two tokens of the
notebook value. The anchor edit applies 87.5% of the donor's rank-two
attention displacement at the notebook window and copies the late
recurrent band selected in the earlier experiment. All proposed edits
copy that same band. They differ only in four coefficients of the
attention write, inside the two donor singular subspaces. The maximum
proposed change in those coefficients is 0.25 times the donor norm.

The model then reads one more neutral interlude. Restore the exact
notebook attention window and late recurrent matrices from a clean
cache that took the same interlude. Measure the difference from clean
in two notebook logit contrasts and two archive logit contrasts,
teacher-forcing the first correct token when probing the second.
Separately record both generated tokens under each of two notebook and
two archive prompts. This distinguishes a change in the model's
preferences from an actual change in the answer.

Symmetric probes of size 0.125 around the anchor estimate the live
effects and the rollback response along the four coordinate directions.
The optimization sees just the canonical cues and one design interlude.
It chooses a ridge step that reduces predicted residue. The constrained
arm confines that step to the numerical nullspace of two initial
first-token contrasts, one for the new notebook answer and one for the
archive answer. The orthogonal control uses the same length inside the
same nullspace but rotates the constrained step by 90 degrees. The
unconstrained arm uses the full four coordinates. These controls
distinguish fitting the residue from merely moving within directions
that preserve the live response at first order.

Proposals use batched warm replay. Verification uses token-by-token
native replay with a fixed padded width of six, including the design
interlude and an unseen interlude that was held out of the fit. The
paired comparison requires exact canonical live notebook and archive
answers from the anchor and candidate, and a maximum 0.5-logit change
on either live first-token contrast. It also requires correct clean
canonical answers for that interlude. Held-out wording and measured
post-reset outcome stay outside this gate. The eight prior fixtures
come from the dose study. Four additional records probe fresh codes.

## What must transfer

For a fixed interlude, the local derivative of a readout after reset
maps a change in edit direction into an output change. If the interlude
changes, both the reference residual and the derivative can change.
For a proposed change $z$, the extra first-order error from using the
old response is bounded by $\|J_{\rm new}-J_{\rm design}\|_2\|z\|_2$,
in addition to the changed anchor residual and the nonlinear remainder.
This gives the trust radius a specific purpose. It controls sensitivity
to a mismatch between local responses and leaves the anchor shift to
be measured separately. Finite native verification is the decision
point for the proposed write.

## Native results

On 0.8B, all 12 records qualified under the canonical clean answers.
The anchor and constrained edit both had 11/12 complete canonical
live answers. Their failures differed. The constrained arm met the
0.5-logit live-contrast tolerance in all 12 cases, but changed a full
answer in one case where the anchor was correct. The gate that checks
both generated tokens catches failures that a first-token match misses.

On the nine jointly eligible pairs, the constrained edit reduced the
canonical trace in 5/9 design interludes and 2/9 unseen interludes. It
beat the norm-matched orthogonal direction in 6/9 on the design path
and 5/9 on the unseen path. Its alternate-cue trace beat the orthogonal
direction in 4/9 and 2/9 respectively. Both the anchor and constrained
edit restored all four complete answers in each eligible pair. On the
three fresh paired cases the constrained edit beat the anchor's
canonical trace in 0/3 on the design path and 1/3 on the unseen path.
Median proposal time was 5.24 s and native verification of all arms
took 29.11 s per qualifying record.

On 2B, six of 12 records qualified using the canonical clean answers.
The anchor and constrained edit had five exact canonical live answers
each. The constrained arm reduced the canonical trace in 5/5 paired
design cases, yet it beat the orthogonal control in only 2/5. The
design-path canonical answers returned in all five cases. None of
those cases had all four correct readouts after rollback, including
for the anchor. On the unseen path only two clean controls qualified
for the paired comparison. The constrained direction reduced the
canonical trace in 0/2 for either comparator. Both complete notebook
and archive answers matched under both wordings in those two cases.
No fresh 2B pair qualified on the unseen path. Median proposal and
verification times were 4.64 s and 27.91 s.

| Checkpoint | Canonical trace wins against anchor, design | Canonical trace wins against anchor, unseen | Wins against same-length control, design / unseen |
| --- | ---: | ---: | ---: |
| Qwen3.5-0.8B | 5/9 | 2/9 | 6/9 · 5/9 |
| Qwen3.5-2B | 5/5 | 0/2 | 2/5 · 0/2 |

Across both checkpoints, native verification confirmed exact equality
at every reset location. Other regions can still carry residue. The
direction fit improved some planned readouts but provided no repeatable
advantage on unseen text. Changing the observer to an alternate wording
also weakened the evidence. Small differences in BF16 scores, the shared
fixed recurrent write, and the narrow attention basis constrain what
these trials can establish about the method. The proven dependency
condition for exact state restoration and the observed behavioral
improvements remain distinct results.

## Reproduction

Use the local CUDA Torch and pinned Transformers stack in
[the warm replay report](QWEN_WARM_CHUNK.md). Pass a Qwen3.5 Base snapshot,
the 0.8B boundary-band discovery receipt, and an output path to the
runner. Both checkpoints use the full prior and fresh cohorts and the
design frozen at `04723d6`.

[Runner](../../visuaml-client/voxel-replay/tools/bench_qwen35_rollback_directions.py) ·
[Summarizer](../../visuaml-client/voxel-replay/tools/summarize_qwen35_rollback_directions.py) ·
[0.8B receipt](../../visuaml-client/voxel-replay/evidence/local-qwen3.5-0.8b-base-rollback-directions-cuda.json) ·
[2B receipt](../../visuaml-client/voxel-replay/evidence/local-qwen3.5-2b-base-rollback-directions-cuda.json)
