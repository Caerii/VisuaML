# Can a query update preserve behavior on other prompts?

The [query learning experiment](LOCAL_GPT2_QUERY_LEARNING.md) showed that a shared edit at GPT-2's final attention block can widen the margin between two candidate names. Bigger edits also moved unrelated logits on those sentences. Here the protections are fitted on separate prompts, and their transfer is evaluated on a third prompt set.

## What the experiment protects

The name task stays the same. A learned vector is added to the final token's query on every prompt. All pretrained weights remain frozen. On the protection side, the run uses 12 calibration prompts and 18 held-out prompts spanning sentence completion, factual associations, and simple lexical relationships. The update never sees the held-out protection prompts during fitting.

On each calibration prompt, preserve the model's original relative probabilities among its eight most probable next tokens. The small conditional distribution gives a tractable local map from query coordinates to changes in prediction. If `p` is this original distribution and `J` is the Jacobian of its logits with respect to the query, the local KL curvature is

```text
Jᵀ (diag(p) − p pᵀ) J .
```

The runner forms the equivalent weighted, centered logit slopes. It differentiates seven logit differences per prompt, since shifting all eight logits together leaves the probabilities unchanged. The resulting protected space has at most 84 dimensions across 12 prompts. A direction perpendicular to those slopes has zero first-order effect on every calibrated log-odds difference. In that direction the quadratic KL approximation also vanishes. Finite steps and other tokens can still change.

## Compared updates

Every policy gets 28 steps and the same radius in query coordinates. The free update fits only the name task. The Fisher penalty uses the local quadratic KL approximation. The finite penalty evaluates the actual KL on the same eight-token conditional distributions. Both penalties use coefficient 0.25. The protected null-space arm projects each optimizer step away from all calibrated slopes. A control removes the same number of randomly chosen directions.

The final evaluation runs the original GPT-2 model with a hook that changes only the specified query. Preservation uses the **full next-token vocabulary**, including tokens omitted during fitting, and compares the original and edited distributions with forward KL. We also count whether the most probable continuation changed. These metrics measure fidelity to the frozen reference on the sampled prompts.

## Results

The measured calibration Jacobian had rank 84. The projected update removed those 84 directions, leaving the same 684 query dimensions as the random projection. Its quadratic calibration KL was below 1e-15 at both budgets. The full-vocabulary KL was positive, as expected for finite updates and an audit beyond the eight-token fitting distribution.

| Query norm | Update | Held-out name loss | Mean held-out full-vocabulary KL | Changed most-probable token |
| ---: | --- | ---: | ---: | ---: |
| 2 | Free | 0.01736 | 0.000596 | 0/18 |
| 2 | Fisher penalty | 0.01764 | 0.000178 | 0/18 |
| 2 | Finite KL penalty | 0.01754 | 0.000193 | 0/18 |
| 2 | Protected projection | 0.01991 | 0.0000850 | 0/18 |
| 2 | Random projection | 0.01784 | 0.000460 | 0/18 |
| 8 | Free | 0.00344 | 0.02462 | 2/18 |
| 8 | Fisher penalty | 0.00428 | 0.00365 | 0/18 |
| 8 | Finite KL penalty | 0.00414 | 0.00357 | 0/18 |
| 8 | Protected projection | 0.00602 | 0.000984 | 0/18 |
| 8 | Random projection | 0.00384 | 0.02117 | 2/18 |

At norm 8, the protected projection produced less full-vocabulary drift than the free fit on all 18 held-out prompts. Mean KL was 25.0× lower while retaining 90.7% of the free fit's reduction in name loss. The unedited model's name loss was 0.03102, and all arms including the baseline chose the correct candidate on all 48 test cases. The random projection provides an equal-dimensional control for the choice of directions. It moved the next-token distribution much more than the calibrated projection.

These are hand-authored samples, and the edit was fitted once to a narrow name task. The experiment checks transfer of preservation to other prompts in one frozen checkpoint. It does not measure accumulation across a sequence of learned tasks.

## Reproduce locally

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
python visuaml-client/voxel-replay/tools/evaluate_local_gpt2_query_protection.py --reload
```

[Prompts, fitting traces, and per-prompt preservation measurements](../visuaml-client/voxel-replay/evidence/local-gpt2-query-protection.json)

The [sequential experiment](LOCAL_GPT2_QUERY_SEQUENCE.md) tests whether accumulating protected updates retains gains from earlier tasks.
