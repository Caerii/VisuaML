# Which recurrent layers carry notebook identity after a distractor?

The [warm-state study](QWEN_WARM_CHUNK.md) found that a saved recurrent
matrix helps read edited attention records. This experiment tests
whether the matrix carries anything specific about the notebook
answer and where that influence sits. It intervenes after the
distractor. The earlier [selective matrix-write experiment](QWEN2B_SELECTIVE_MATRIX_WRITE_RESULTS.md)
patched before propagating the distractor.

## Interventions

Each record has an original notebook code, a desired notebook code,
and an unrelated foil code. All three transcripts share the same
distinct archive code and distractor. Original and corrected text
must pass canonical notebook and archive controls for inclusion.
Alternate wordings and foil recall have their own clean-control
denominators. The cases reuse the fact set from the prospective
transfer study, with a separate third code frozen for each record.

The two checkpoints divide their 18 recurrent layers into three
groups of six ordered by depth. Each native factorial cell changes
one or more recurrent matrices after the distractor. It holds
the recipient convolution tail fixed and uses either the original
attention cache or a half-norm rank-two notebook edit. The eight
recurrent subsets at each attention setting supply the first-order,
pairwise, and three-way terms. All four cue readouts are taken even
if the canonical query fails.

The foil replaces the same layer matrices with the change induced
by the third code. Each foil direction is rescaled to match its
corresponding desired donor's Frobenius displacement in that layer
before the native cache cast. The primary identity contrast is

$$
(\ell_{\rm new}-\ell_{\rm foil})_{\rm desired\ donor}
-
(\ell_{\rm new}-\ell_{\rm foil})_{\rm foil\ donor}.
$$

A positive contrast indicates content-dependent influence at the
same layers and nominal norm. The stronger two-way check requires
the desired donor to move that contrast upward from attention-only
and the foil donor to move it downward. Exact two-token recall with
archive preservation is a separate outcome. All identity claims
condition on the foil transcript passing its canonical control.

## Composition and transfer

Let $f(S)$ be the desired-first-token logit minus the old-first-token
logit for a set $S$ of transplanted layer bands, at fixed attention
dose. The additive prediction of $f(EML)$ is
$f(E)+f(M)+f(L)-2f(\varnothing)$. Adding pairwise corrections gives
$f(EM)+f(EL)+f(ML)-f(E)-f(M)-f(L)+f(\varnothing)$.
These are within-case predictions from smaller interventions. Their
errors describe where a portable additive summary would fail.
Existing Lean proofs check the cancellation identities for exact
finite differences.
[Pairwise contrast proof](../../visuaml-client/voxel-replay/proofs/InteractionContrast.lean) ·
[Third-order contrast proof](../../visuaml-client/voxel-replay/proofs/ThreeGateInteraction.lean)

One transfer check selects the best single band by median identity
contrast on the first six declared 0.8B cases that pass the controls.
It freezes that band for the remaining six case positions on both
checkpoints. The comparison is with attention-only and all-band
writes. The cohort is reused from earlier work, so the held-out
split applies to this selector.

Every factorial arm is read in the native serial path and in the
warm block path from a cloned cache. Batches have eight lanes,
including padding for the final group. The native result supplies
the causal readouts. The warm comparison checks emitted tokens and
logit gaps under these wider state interventions. Timing covers
only the two readout paths after cache construction.

## Qwen3.5-0.8B Base

Eleven cases qualified on the canonical, alternate-wording, and
foil controls. At the half-strength attention dose, the late-band
desired donor moved the new-versus-foil logit gap above attention-only
and the unrelated donor moved it below on **8/11** cases. The desired
donor exceeded the foil on **10/11**, with a median contrast of
**0.25 logits**. The corresponding median contrasts for early and
middle were **0.00** and **0.125**. Across bands and cases the largest
relative mismatch in the stored donor and foil displacement norms
was about **0.21%**.

Recurrent donor writes without the attention edit yielded **0/11**
complete canonical passes. With half-strength attention, every
subset, including the empty and full subsets, passed **2/11** on the
canonical cues. The archive was correct in each desired-donor
condition. The signed first-token response therefore resolves a
layer-specific identity effect below the threshold for changing the
complete answer at the chosen dose.

Additive singleton effects predicted the full first-token margin
with mean absolute errors **0.057 logits** at zero attention and
**0.040 logits** at half attention. Adding pairwise terms gave
**0.063** and **0.045** respectively. These are small absolute
residuals in the native batch and do not establish a universally
additive circuit. The full warm and serial paths differed on
**10 of 880** cue readbacks. Warm reduced the timed readout stage
from **144.99 s to 42.22 s**; the analysis uses serial outputs.
[0.8B CUDA receipt](../../visuaml-client/voxel-replay/evidence/local-qwen3.5-0.8b-base-boundary-bands-cuda.json)

## Qwen3.5-2B Base

Six cases qualified on the canonical controls, two of those also on
both alternate wordings, and four on the foil control. The late-band
identity contrast was positive with the expected two-way shift in
**4/4** foil-qualified cases. Its median was **0.656 logits**.
Early and middle had medians of **0.031** and **0.063**. The largest
stored foil norm mismatch was about **0.12%**. The late band picked
from five qualifying 0.8B discovery cases retained positive identity
contrasts on **5/6** held-out 0.8B cases and **2/2** foil-qualified
held-out 2B cases. Those denominators limit the transfer claim.

No band reached complete canonical recall without attention. At
half-strength attention, the middle-plus-late and all-band writes
each rescued **one of six** cases, Kenya. The late band alone and
attention alone passed zero. Kenya qualified on canonical controls
only. The archive cue stayed correct across all desired-donor
conditions. There was no four-cue pass in the two fully qualified
2B cases at this dose.

Kenya shows why the strongest alternative token matters. The late
band moved the desired-versus-old notebook gap from **0.00** to
**+0.75** logits. The archive token still led on the notebook cue
by **0.125** logits. Adding the middle band left desired-versus-old
at **+0.75**, but moved desired-versus-archive to **+0.0625**,
and the full notebook answer passed. The combination crossed an
output threshold even though its desired-versus-old contrast did
not increase.

Additive prediction errors were **0.073 logits** at both attention
doses. Adding pairwise terms gave **0.073** and **0.063** logits.
Warm replay differed on **12 of 480** cue readbacks. It reduced
timed readout from **75.97 s to 22.78 s**.
[2B CUDA receipt](../../visuaml-client/voxel-replay/evidence/local-qwen3.5-2b-base-boundary-bands-cuda.json)

## Frozen dose test

The discovery rule chose the late band. A separate test freezes that
band and uses eight fresh record combinations. It compares rank-two
attention at doses **0.50, 0.625, 0.75, 0.875, and 1.0**, alone
and with those six donor matrices. The minimum reported dose is
the smallest successful point observed on this grid. Attention
norm and recurrent displacement are recorded separately.
[Dose runner](../../visuaml-client/voxel-replay/tools/bench_qwen35_boundary_dose.py)

Seven fresh 0.8B records passed all clean controls. The late donor
band lowered the minimum grid dose for four **four-cue** successes
and left three at their original minimum. At dose 0.625 the fully
verified count rose from **2/7 to 5/7**. The median minimum fell
from **0.75 to 0.625**. Neither route lost a pass at a larger grid
dose in this sample. Both archive cues stayed correct in all 70
candidate observations. The smaller attention write comes with the
additional six recurrent-matrix writes.

Three records moved from 0.75 to 0.625. Portugal moved from 0.875
to 0.75 because the late band rescued the alternate notebook cue.
In Egypt, the first desired token already won on both prompts at
0.625 without the recurrent transplant. The band strengthened
complete recall there, so the effect cannot be counted from the
first-token gate alone.
[0.8B fresh dose receipt](../../visuaml-client/voxel-replay/evidence/local-qwen3.5-0.8b-base-boundary-dose-cuda.json)

On 2B, four fresh records passed the canonical controls. The band
lowered the minimum canonical dose in **3/4**. Sweden was the only
case to qualify on both alternate wordings. Its four-cue minimum
fell from **0.625 to 0.50**. The archive passed across both routes
and all doses on the qualified cues. These data support a small
cross-width transfer of the intervention; the stricter 2B result
comes from one case.
[2B fresh dose receipt](../../visuaml-client/voxel-replay/evidence/local-qwen3.5-2b-base-boundary-dose-cuda.json)

## Indexed evidence

From the replay directory, compile the native factorial and dose receipts alongside
the original recall studies with the existing motif index.

```powershell
uv run --project ../.. --locked --group research python tools/recall_discovery.py evidence evidence/local-recall-boundary-index.json --boundary-bands --benchmark
```

Boundary observations carry checkpoint, band, attention dose,
discovery or held-out split, and canonical or audited scope. The
index requires absolute archive correctness for a joint success
and measures losses relative to the unedited batched condition in
the factorial. Fresh dose observations use attention-only at the
same dose as their baseline.
Foil contrasts stay in the linked native receipts so that an
unrelated notebook answer cannot count as a successful donor edit.

The compiled snapshot contains **937 observations**, including **545**
new boundary records with source pointers verified against the native
receipts. A late-band, half-attention query over the 0.8B held-out
cases returns six canonical records with one joint pass and six
audited records with zero joint passes. The fresh audited dose query
at 0.625 returns seven records with five joint passes. On **119,936** replicated
records the broader held-out exact-guard query returned 23,040
matches. Median lookup time was **37.68 ms** versus **152.98 ms** for
an independent full scan. The workload was replicated from the 937
observed records.
[Compiled recall snapshot](../../visuaml-client/voxel-replay/evidence/local-recall-boundary-index.json)

Use the CUDA Torch and locked dependencies from the
[warm-chunk study](QWEN_WARM_CHUNK.md). The factorial runner takes a
checkpoint and output path. The dose runner takes a checkpoint, the
0.8B factorial receipt, and an output path. Both accept `--device cuda`.
The measured factorial runner was frozen at `156a103` and the dose
runner at `c0a1b97`. The receipts include hashes of the
executed source and the dose study's discovery receipt.

[Intervention runner](../../visuaml-client/voxel-replay/tools/bench_qwen35_boundary_bands.py) ·
[Receipt summary](../../visuaml-client/voxel-replay/tools/summarize_qwen35_boundary_bands.py)
