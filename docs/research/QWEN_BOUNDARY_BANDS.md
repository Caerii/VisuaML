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

## Indexed evidence

From the replay directory, compile the two native receipts alongside
the original recall studies with the existing motif index.

```powershell
uv run --project ../.. --locked --group research python tools/recall_discovery.py evidence evidence/local-recall-boundary-index.json --boundary-bands --benchmark
```

Boundary observations carry checkpoint, band, attention dose,
discovery or held-out split, and canonical or audited scope. The
index requires absolute archive correctness for a joint success
and measures losses relative to the unedited batched condition.
Foil contrasts stay in the linked native receipts so that an
unrelated notebook answer cannot count as a successful donor edit.

[Intervention runner](../../visuaml-client/voxel-replay/tools/bench_qwen35_boundary_bands.py) ·
[Receipt summary](../../visuaml-client/voxel-replay/tools/summarize_qwen35_boundary_bands.py)
