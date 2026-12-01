# Choosing which old examples to protect

The [correction experiment](LOCAL_GPT2_QUERY_CORRECTION.md) nearly eliminated drift on its calibration examples. Held-out retention barely changed. This study keeps the rank of the protection fixed and changes how the calibration examples are chosen.

## Equal-sized protections

The experiment uses the same frozen GPT-2 checkpoint, three tasks, two orders, and update budgets as the [sequential learning study](LOCAL_GPT2_QUERY_SEQUENCE.md). The new task still uses its original fitting examples. At each stage, all policies preserve the same 70 directions from the generic prediction audit and add eight margin directions per earlier task. They measure those directions at the current cumulative query edit. The runner verifies that every arm adds the same rank.

One policy takes eight evenly spaced rows from the original training set. The other policies draw from a bank with four extra templates for each task. The banks have 96 name prompts and 24 each for capitals and opposites. The banks use training items. Held-out items and templates are excluded. Two policies select randomly with fixed seeds. The remaining policy selects the most sensitive candidate first, then chooses each new candidate by how much of its normalized slope lies outside the directions already selected. Before selection it removes the protected directions from the generic guard and from earlier tasks already processed at that stage.

## What coverage measures

For each held-out task, the runner computes the local Jacobian of the score margins at the start of the update. Project its rows into the space left by the generic guard. Then project them into the smaller space allowed by task-specific protection. The fraction of squared row norms removed by the second projection is the reported held-out coverage. It measures how much local sensitivity the added constraints remove. Held-out derivatives are used only for evaluation.

For steps sampled uniformly on a sphere in the allowed subspace, the expected squared linear margin change is `radius² × ||J P||²_F / dimension`, where `P` is the orthogonal projector into that subspace. This follows from the isotropic covariance of the sampled step. Equal rank means the coverage comparison has the same dimension in each arm. The optimizer chooses a particular direction, so the coverage metric does not determine how far an actual fitted step moves the old margins. The runner measures that finite movement separately.

## Results

The ranks were 70, 78, and 86 at the three stages for every selector in both orders. Every fitted update reached norm 4. The following comparisons are from the last stage. Coverage is the share of held-out sensitivity beyond the generic guard that the task-specific constraints remove. Drift is the finite movement of the earlier task's held-out margins in logits RMS.

| Earlier task and order | Original coverage | Diverse coverage | Original drift | Diverse drift |
| --- | ---: | ---: | ---: | ---: |
| Names, names first | 39.5% | 33.5% | 0.1035 | 0.0904 |
| Capitals, names first | 65.8% | 65.1% | 0.0405 | 0.0674 |
| Opposites, opposites first | 26.7% | 30.7% | 0.0750 | 0.0564 |
| Capitals, opposites first | 61.7% | 60.8% | 0.1257 | 0.1877 |

Diverse selection reduced finite movement in four of six earlier-task comparisons with original selection, and both capitals comparisons moved more. It reduced drift on names in the final names-first step despite covering less held-out sensitivity. Both random draws from the expanded bank covered less held-out sensitivity than the original subset in all six comparisons. Original selection had lower final loss than diverse selection for each task and order. Unrelated mean full-vocabulary KL stayed between 0.00083 and 0.001 across the final arms.

This experiment found no consistent advantage from expanding the paraphrase bank and selecting by gradient diversity. Candidate novelty, local held-out sensitivity, and retention after an optimizer step answer different questions. The evidence covers one checkpoint, four hand-authored paraphrases per task, and two random draws.

## Reproduce locally

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
python visuaml-client/voxel-replay/tools/evaluate_local_gpt2_query_coverage.py --reload
```

[Selected rows, held-out slopes, and actual finite updates](../visuaml-client/voxel-replay/evidence/local-gpt2-query-coverage.json)

The [update-alignment study](LOCAL_GPT2_QUERY_ALIGNMENT.md) selects examples for the optimizer's tentative direction and measures the resulting acquisition and retention trade-off.
