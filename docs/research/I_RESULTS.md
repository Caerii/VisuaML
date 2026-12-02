# Predictive developmental architecture science

This follow-up keeps six empirical questions and their claim boundaries explicit. The frozen design uses the existing Natural Stories panel, the 60 archived scope checkpoints, disjoint random seeds for new architecture candidates, and new modular-proposal splits. The H-phase evidence stays intact. [H-phase methods and evidence](H_RESULTS.md)

## I1 — Benchmark alignment and ranking

The Natural Stories maintainers announced the original self-paced reading correction on **May 12, 2025**. Our contribution is the version-specific audit of Brain-Score's packaged artifact and the size of the change in the comparison. On **661,765 common trials across 8,204 words, 174 readers and ten stories**, all three checkpoints have a larger raw drop from packaged to corrected than zero in the joint reader/story interval. The observed ranking stays DistilGPT-2, GPT-2, Qwen across packaged and corrected times and all tested offsets from −3 through +3. The maximum raw correlation for each is at (+1). Model ranks are point estimates for three local checkpoints with fixed 128-token contexts. [Standalone review note](NATURAL_STORIES_ALIGNMENT_NOTE.md) · [Release announcement](https://github.com/languageMIT/naturalstories#natural-stories-corpus)

## I2 — Certified nonlinear readout

The scope now includes the true nonlinear final normalization module of GPT-2 and Qwen. Export the pre-normalization position plus a bounded rank-two edit. For each rival, the positive-margin condition becomes an affine numerator plus a scalar multiple of the square root of a quadratic. Cover each inadmissible box with a rejecting competitor and recursively cover both halves when splitting. The verifier accepts a certificate only if the boxes cover the whole trust region and every leaf fails the margin requirement. Differential evolution checks the actual full-vocabulary margin and provides candidate witnesses. The interval-only comparison and the Hessian-envelope comparison use identical split budgets and active competitors. The proof is exact for the represented decimal-to-binary64 coefficient export interpreted as rational coefficients. Native witnesses are independently checked through the pinned full-vocabulary head and normalization. [Functional geometry manuscript](FUNCTIONAL_GEOMETRY.md)

**11 of 16 cases** were certified infeasible for the declared positive margin on the exported operator. All eight GPT-2 cases and three Qwen cases were infeasible. The remaining five Qwen cases supplied full-vocabulary native witnesses. Interval-only verification already obtained all eleven certificates and visited the same 164 boxes. The Taylor envelope gave no additional wins here. Exact rational rechecking also validated all 45 earlier affine dual certificates with explicit residual support bounds. [Nonlinear certificates and native witnesses](../../visuaml-client/voxel-replay/evidence/local-i2-nonlinear-certificates.json)

## I3 — Adaptive verification costs

A neural DAG with deterministic 16-dimensional tanh transforms persisted values, topology identity and Merkle state in SQLite WAL with full synchronization. A predictor trained on 18 workloads froze its forecasts before measuring a separate 18 confirming workloads. It includes dirty fraction and direct boundary fraction, plus graph size. Compare full authenticated rebuilding from authoritative inputs, dirty-scan memoization, reverse invalidation, per-entry path authentication and shared Merkle multiproofs. The policy chooses among the modes maintaining an authenticated root. The other modes measure the cost of working in a trusted ephemeral setting.

The policy selected the fastest authenticated mode **16/18** times. With workload feature extraction and prediction charged, it was **2.40× faster than rebuild at the median** and won **17/18**; its median overhead relative to the measured oracle was **16.8%**. All **792** declared updates matched recomputation in all modes. Multiproofs reduced digest calls from **484,762 to 215,368** across both seeds and gave **1.12×** median speed relative to per-entry authentication in confirmation. An abruptly exited writer left the committed cache intact. The reopened cache authenticated, a deliberately modified value was rejected, and an edited graph installed a different topology and root. Graph edits use full atomic rebuilding. [Persistent experiment receipt](../../visuaml-client/voxel-replay/evidence/local-i3-adaptive-repair.json) · [Repair manuscript](VERIFIED_INCREMENTAL_REPAIR.md)

A separate persistent replay compiled the actual H4 scope-supervised checkpoint into scope and reference branches for 48 cached requests. All 84 changed-request logits matched the native forward pass and all cached outputs matched the full rebuild. Authenticated replay was **10.30× and 11.30×** faster than authenticated rebuild in the two local batches. Conventional unauthenticated memoization was faster than either incremental authenticated run. The inputs come from the controlled scope language and each update touches one independent request. [Trained-model replay receipt](../../visuaml-client/voxel-replay/evidence/local-i3-learned-repair.json)

## I4 — Longitudinal remeasurement

Reload and hash-check all 60 H snapshots. Recompute exact scope, address binding, effective rank, matched-dose causal sensitivity and behavior on newly generated folds. Predict depth-four authorized exactness at step 480 from step 30 and withhold both the target seed and the target scope-control arm from training each regressor. Mean absolute error was **18.28 percentage points** using training loss, validation loss and accuracy, parameter count and dense multiplication budget. Adding effective rank reduced it to **13.33 points**. Adding the mechanistic measurements returned **13.50 points**. The added probes did not improve on the spectral predictor. The archive contains four related variants and three seeds. [Development receipt](../../visuaml-client/voxel-replay/evidence/local-i4-i6-development.json)

## I5 — Conditional motif usefulness

Cross nine budgets and three new seeds with matched proposal parameter shapes, initialization, optimizer, regularization and 120 gradient batches. Compare zero, irrelevant, relevant, identical handcrafted, scaled and learned features. Also test temporary guidance, annealing, late removal, distillation and pretraining on shifted outputs. Distillation pays for additional forward passes. The symbolic verifier independently checks the paired proposals. Use the original 10% gate on both held-out slices.

The fixed feature raised top-one validity from **1.0% to 9.6%** at 64 examples and reduced it from **85.9% to 52.3%** at 256. The identical handcrafted input matched exactly. Scaling recovered much of the 256-example performance (**78.6%**). The learned gate first passed at **96, 128 and 128** examples versus **128, 128 and 176** for the zero-feature baseline. Charging all tested smaller budgets plus training, inference and verification at the first passing budget gives median elapsed time **0.91 s** versus **1.39 s** for zero. The fixed feature gave **0.83 s**, with more variability in the first passing sample budget and markedly poorer 256-example validity. These timings describe a small audited CPU run. The task still admits direct symbolic solution. [Proposal curves and receipts](../../visuaml-client/voxel-replay/evidence/local-i4-i6-development.json)

## I6 — Prospective architecture selection

The bounded search crosses scope factorization and routing, an initially aligned scope readout, and slot-local versus dense reference features. Every arm has the same trainable shapes, example order, batch and update count. The slot-local design uses masked dense arithmetic, and the extra routing/masking cost is reflected in measured time. Save all early scores and choices at step 30, before any candidate crosses that step or sees the three final task splits. Finish all candidates to measure counterfactual selection and archive the final weights. Compare random, early validation loss, a conventional feature predictor, a spectral predictor, a functional-geometry predictor and a restricted motif-guided selector.

The search uses a fixed table of eight architectures and independently generated depth, binding and composition variants. It provides no evidence about arbitrary architectures or unstructured language. Timing includes candidate training, and the common early-screening investment differs from training one random candidate without a screen. [Development receipt](../../visuaml-client/voxel-replay/evidence/local-i4-i6-development.json) · [Prior fixed-space benchmark](https://arxiv.org/abs/2001.00326) · [Prior untrained proxy](https://proceedings.mlr.press/v139/mellor21a.html)

The restricted motif selector achieved **45.3% authorized exactness** on the first depth-four cohort versus **28.2%** for early validation loss, **38.6%** for the spectral selector and **40.5%** for unrestricted geometry. Freeze a second selection plan on four new seeds with two controls restricted to the identical modular/aligned candidates. Motif-guided selection reached **48.6%**, compared with **37.4%** for random within that shortlist and **32.9%** for validation loss within it. On the separate shifted-binding task it reached **55.6%** versus **43.6%** and **38.2%** respectively. Across all second-cohort candidates, the full geometry forecast had **12.47-point MAE**, versus **14.21** spectral and **16.09** conventional. These are positive prospective results within a restricted generator and seven seeds, with 56 saved trained candidates. An end-to-end architecture-search cost advantage remains unestablished. [Second prospective cohort](../../visuaml-client/voxel-replay/evidence/local-i6-confirmation.json)

## I7 — Reproduce or review

Run from `visuaml-client/voxel-replay` using the previous research environment and private corpus/checkpoint directory. Keep SQLite databases, native stimulus traces and architectures' raw weights outside version control. Preserve the separate normalization, repair and comparative claims in their manuscripts.

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:OPENBLAS_NUM_THREADS = '1'
python -m natural_stories.lag_ranking DATA DATA/i1-lag.json
python -m natural_stories.nonlinear_certificate DATA/i2-final.json
python -m natural_stories.nonlinear_certificate DATA/i2-final.json --verify-export
python tools/evaluate_adaptive_repair.py DATA/fresh-durable-runs DATA/i3-final.json
python tools/evaluate_learned_repair.py DATA/scope-checkpoints/scope-scope_supervised-111-480.npz DATA/learned-durable DATA/i3-learned.json
python tools/evaluate_developmental_architecture.py DATA/scope-checkpoints evidence/local-h4-h5-development.json DATA/new-architecture DATA/i4-i6-final.json
python tools/evaluate_developmental_architecture.py DATA/scope-checkpoints evidence/local-h4-h5-development.json DATA/second-architecture DATA/i6-confirmation.json --second-cohort
```

The [geometry](FUNCTIONAL_GEOMETRY.md), [repair](VERIFIED_INCREMENTAL_REPAIR.md), and [comparative mechanisms](COMPARATIVE_LANGUAGE_MECHANISMS.md) manuscripts remain separate. The [alignment note](NATURAL_STORIES_ALIGNMENT_NOTE.md) includes the independently reproducible comparison intended for maintainer review.
