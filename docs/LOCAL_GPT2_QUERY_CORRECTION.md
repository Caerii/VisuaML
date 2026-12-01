# Correcting drift while learning a later task

The [sequential experiment](LOCAL_GPT2_QUERY_SEQUENCE.md) froze a protection for the duration of each new task. That protection used the gradient of earlier scores just before the task started. This follow-up asks whether refreshing it during the task, or correcting the observed finite error, preserves more of the earlier gains.

## Why a correction can help

Suppose the old score vector is `r(w)`. A step `δ` in the null space of its current Jacobian makes `J(w)δ = 0`. The old scores can still move by a term of order `||δ||²` when their Jacobian is locally Lipschitz. At the new point, a local least-squares solve can change the query in a direction that cancels this measured residual.

In the ideal case, the new Jacobian can solve for the entire residual in the allowed directions, and the correction stays within the step budget. The correction is order `||δ||²` if the inverse is bounded. The residual after correction is then order `||δ||⁴` by the same Taylor bound applied to the correction. This is a local statement. Damping, directions excluded by generic protection, and clipping to the norm budget can leave some residual uncancelled.

## What ran locally

The tasks, frozen GPT-2 checkpoint, name pairs, guard prompts, and audit prompts are inherited from the sequential experiment. The two orders are names → capitals → opposites and its reverse. Each arm uses 24 gradient steps per task and an update norm bounded by 4. It uses earlier-task training examples to protect their score margins. Test prompts remain separate.

The earlier baseline refreshes the Jacobian only at the start of a new task. The within-task refresh arm splits the same 24 steps into four chunks and refreshes before each chunk. The correction arm also computes a damped least-squares repair after each chunk. It proposes a correction in the allowed query directions and checks up to three step sizes, accepting a change only if it reduces the aggregate old training-margin error. The repair target is the old score vector immediately before the current task. The new task uses the same gradient-step budget, and the correction performs additional gradient and replay work.

Final held-out comparisons use a live hook in pretrained GPT-2. The cached readout checks against that hook. The first-stage readouts exactly match the earlier experiment, where there is no earlier task to protect. After each later stage, the evidence compares old training margins, held-out task losses, and unrelated full-vocabulary drift.

## Results

| Order | Earlier task at final update | Refresh within task, drift in logits RMS | Also correct, drift in logits RMS |
| --- | --- | ---: | ---: |
| Names first | Names | 0.002278 | 0.00000453 |
| Names first | Capitals | 0.004384 | 0.00000289 |
| Opposites first | Opposites | 0.005372 | 0.00000797 |
| Opposites first | Capitals | 0.022066 | 0.00007244 |

Across all six earlier-task comparisons, adding the correction reduced training-margin movement by 131× to 2,170× versus refreshing within the task alone. Every accepted repair reduced measured error, and both arms finished every stage at the same update norm to numerical precision.

Final held-out losses differed by at most 0.00012 between the two policies, with no change in correct counts. The direction of the loss difference varied by task. Mean full-vocabulary drift on the same unrelated audit also changed little. It was approximately 0.00075 in the names-first order and 0.00086 in the opposites-first order for both policies. The correction reliably held the older scores that it was given, but this experiment found no corresponding advantage on held-out prompts.

The measured errors are finite. They do not measure a convergence exponent, and the ideal fourth-order result remains conditional on a well-conditioned, unclipped correction. The experiment covers two orders in one frozen checkpoint.

## Reproduce locally

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
python visuaml-client/voxel-replay/tools/evaluate_local_gpt2_query_correction.py --reload
```

[Detailed scores and correction traces](../visuaml-client/voxel-replay/evidence/local-gpt2-query-correction.json)

The [coverage study](LOCAL_GPT2_QUERY_COVERAGE.md) holds the number of protected directions constant and compares how the calibration examples are chosen.
