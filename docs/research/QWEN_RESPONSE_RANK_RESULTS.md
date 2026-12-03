# Response weighting in a rank-two attention-cache write

The experiment isolates **which direction to write** under a fixed
rank cap. It uses post-distractor cache snapshots and alters the attention
keys and values between the start of the notebook code and the start of
the distractor. The recurrent cache stays at its original value. This
port differs from the pre-distractor recurrent-matrix shortlist study.

For each case, take the top two left and right singular vectors of the
corrected-minus-original cache. Their four outer products are
orthonormal, and any mixture has matrix rank at most two. Ordinary
reconstruction places weight only on the diagonal terms. The editor can
also use the two cross terms. All candidates use the same upper norm
limit across those directions. A second reconstruction control uses the
exact norm of the protected edit. These norms refer to the continuous
write before casting back to the cache dtype.

The editor estimates two response rows from balanced positive and
negative perturbations. The target reads the first new code token
against the first old code token at the notebook cue. The guard reads
the same pair in reverse at the archive cue. The fit asks for a one-logit
target lead and penalizes change to the guard. An unprotected fit uses
the same measurements and zero guard weight. These rows can disagree
with greedy generation when a third token wins or a later token fails.

Admission uses two held-out cues and requires the full two-token answer
on both, plus preservation of country recall where the original model
had it. The hidden audit adds a new-code paraphrase and an archive
paraphrase. It reports both the full denominator and the subset where
the corrected text can answer the new paraphrase and the original text
can answer the archive paraphrase. Results use single-candidate native
decoding. Calibration probes are batched, so their discrepancies from
native observations include finite-radius and numerical effects.

The eight fact pairs are the previously used shared-basis cohort. The
solver, guard weight and test wordings were frozen before this comparison.
Both checkpoints use the same cases and settings. Each still provides its
own donor cache and response measurements. This setup tests transfer of
the procedure across widths within one model family.

## Qwen3.5-2B Base

| Write | Admission | Admission with original archive recall | Original archive answers lost | Charged seconds |
| --- | ---: | ---: | ---: | ---: |
| Full attention window | 6/8 | 6/8 | 0/8 | 68.39 |
| Rank-two reconstruction | 2/8 | 1/8 | 1/8 | 68.14 |
| Fit target only | 0/8 | 0/8 | 0/8 | 71.45 |
| Fit target and guard | 0/8 | 0/8 | 3/8 | 73.60 |
| Reconstruction at protected fit's norm | 2/8 | 1/8 | 1/8 | 74.15 |

All eight original controls recalled the archive with the fitting cue.
The soft guard fit lost three of those answers. Its native pair margin
deviated from its local prediction by an average of 1.49 logits at the
target and 1.46 at the guard. The protected fit and its rescaled
reconstruction control had equal pre-cast norms to within
`4e-13`. Charges sum prefilling, basis construction, verification and
the measurement or fit used to construct each arm. The matched-norm
control is charged for finding the protected fit's norm. These are
instrumented stage totals from this experiment, excluding model load.

The local target-guard cosine ranged from -0.994 to -0.975. The exact
zero-drift limit for the estimated rows could reach only 11–22% of the
unrestricted maximum target gain. It predicted that none of the initial
target pair margins could reach positive while keeping the fitted guard
unchanged. The soft-guard edits sometimes achieved a positive pair
margin and still failed full admission. The ceiling applies to the
linear model, its donor-derived edit directions, and its stated guard.

The hidden target paraphrase passed **0/8** on corrected text, even
though corrected controls passed admission in three cases. This makes
the hidden joint endpoint uninformative in this run. The fitting-cue
archive checks in the table are descriptive and share a cue with the
editor. [CUDA receipt](../../visuaml-client/voxel-replay/evidence/local-qwen-response-rank-2B-cuda.json)

## Qwen3.5-0.8B Base

| Write | Admission | Admission with original archive recall | Original archive answers lost | Charged seconds |
| --- | ---: | ---: | ---: | ---: |
| Full attention window | 1/8 | 1/8 | 0/8 | 80.29 |
| Rank-two reconstruction | 1/8 | 0/8 | 1/8 | 78.86 |
| Fit target only | 0/8 | 0/8 | 0/8 | 85.98 |
| Fit target and guard | 0/8 | 0/8 | 2/8 | 82.63 |
| Reconstruction at protected fit's norm | 1/8 | 0/8 | 1/8 | 83.75 |

The smaller checkpoint reproduced the ordering of the rank-two methods.
The fitted rows had cosines from -0.996 to -0.950, leaving 9–31% of
unrestricted target gain at zero fitted guard drift. The estimated
linear ceiling predicted no positive target pair margin at zero drift
in any of the eight cases. The protected fit's native margin errors
averaged 0.87 and 0.71 logits at target and guard. Neither the hidden
target on corrected text nor the hidden archive cue on original text
passed in any case. The checkpoints have the same 24-layer attention
schedule and different hidden widths. Their stage totals were measured
sequentially on the same RTX 3080 with PyTorch's fallback recurrent
implementation, so this experiment does not benchmark an optimized backend.
[CUDA receipt](../../visuaml-client/voxel-replay/evidence/local-qwen-response-rank-0.8B-cuda.json)

## Follow-up that can distinguish the mechanisms

The fixture uses the same code for the archive and the unedited
notebook. The two fitted margins also reverse the same token pair.
Consequently, near-opposite gradients could come from this shared code
and readout choice, or from the edit port moving both contexts through
a shared reader. The current experiment cannot distinguish them.

Cross archive-code identity (same as old notebook code or distinct) with
the margin definition (fixed token pair or the correct answer against a
rival chosen from its original logits). Freeze the rivals before edits.
Then compare the attention window with the identified query reader and
a joint write-plus-reader candidate. Keep norms and verification costs
explicit. A shared-reader hypothesis predicts that changing the reader
port should expand the protected response range even after the archive
gets its own code and rivals. A readout-artifact hypothesis predicts
that removing the shared token pair should weaken the apparent conflict
before moving to a new port. Require correctly answered unedited and
corrected-text controls before evaluating any new semantic cue.

## Qualifying replacement prompts

A separate clean-text run evaluates whether the original text recalls
its notebook and archive codes and the corrected text recalls its new
notebook code. It chooses from four paired paraphrases on four development
facts, requires at least three joint successes, freezes that pair, then
uses the same threshold on four fresh facts. The canonical cues are run
as a reference. No edits enter this experiment.

On 2B, the selected pair, “Notebook access code:” and “Archive access
code:”, passed **3/4** on development and **3/4** on the fresh facts.
The canonical cues passed **4/4** on both. This qualifies one surface
wording change for this control fixture and checkpoint.
[2B CUDA receipt](../../visuaml-client/voxel-replay/evidence/local-qwen-qualified-wordings-2B-cuda.json)

On 0.8B, that pair passed only **1/4** on development. The selected
alternative adds a question before the canonical field label and
passed **4/4** on development and **4/4** on the fresh facts. The
canonical cues also passed **4/4** on both. The qualified alternative
tests robustness to extra context around the same final cue. Stronger
lexical generalization on 0.8B remains open. Neither qualification run
retests the edits or changes their outcomes.
[0.8B CUDA receipt](../../visuaml-client/voxel-replay/evidence/local-qwen-qualified-wordings-0.8B-cuda.json) ·
[Qualification runner](../../visuaml-client/voxel-replay/tools/qualify_qwen_recall_wordings.py)

## Reproduction

Run from the replay directory with the CUDA Torch environment and the
locked research dependencies on the Python import path. Pass each local
checkpoint snapshot as a directory.

```powershell
uv run --no-project --python C:/Github/VisuaML-brain-score-data/research-venv/Scripts/python.exe python -c 'import sys, torch, runpy; sys.path[:0]=["C:/Github/VisuaML-brain-score-data/uv-research-locked/Lib/site-packages", "tools"]; runpy.run_path("tools/bench_qwen_response_rank.py", run_name="__main__")' $checkpoint $receipt --device cuda
$env:UV_PROJECT_ENVIRONMENT = 'C:/Github/VisuaML-brain-score-data/uv-research-locked'
uv run --project ../.. --locked --group research python tools/summarize_qwen_response_rank.py $receipt
```

The wording run uses the same CUDA invocation with
`tools/qualify_qwen_recall_wordings.py` substituted for the rank runner.

[Runner](../../visuaml-client/voxel-replay/tools/bench_qwen_response_rank.py) ·
[Summarizer](../../visuaml-client/voxel-replay/tools/summarize_qwen_response_rank.py) ·
[Linear guard response limit](LINEAR_GUARD_RESPONSE.md)
