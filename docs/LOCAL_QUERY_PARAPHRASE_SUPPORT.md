# Paraphrase-aware support for task routing

The [first reference-bank test](LOCAL_QUERY_ROUTING_SUPPORT.md) rejected every observed false edit in the opposites-only stage, but it also rejected most valid prompts. This experiment asks whether judging prompts against a broader set of phrasings, or removing common changes due to phrasing, improves that trade-off.

## Three support scores

All three policies veto the same ridge router. They compare a prompt with a reference bank containing four paraphrases per task. These paraphrases replace the earlier two templates in the support bank, so the comparison changes both the number and wording of templates. Each split reserves two lexical items for distance calibration and uses the other four for its reference bank. For the names task an item is a name pair, and the bank also varies name order and giver. Held-out items and templates are used only for evaluation.

- **Expanded bank** uses angular distance in the original centered residual coordinates.
- **Template projection** first removes the directions spanned by the mean residual changes between the four templates. The same reference items contribute to every template mean. The basis is estimated from reference items alone. Normalization happens after projection.
- **Relative support** also subtracts the prompt's nearest distance to the unrelated calibration bank from its nearest task distance. This asks how close the prompt is to the task in comparison with the known background.

If a change in wording adds a vector in the fitted template subspace, the projection removes it exactly. This is a statement about the fitted linear subspace. Real paraphrases can move the residual in other directions, and the fitted directions can carry task information too. Subtracting a background distance likewise helps only when the known background represents the relevant alternatives.

The score threshold is the same calibration rank cutoff of 0.20 in all three policies. The three predeclared item splits measure sensitivity to the calibration choice. The live model evaluation uses the first split, both with only the opposites edit installed and after all edits are installed. The underlying ridge-gap routes must match the prior experiment at every stage.

## Results

The fitted template span had rank nine in each model and split. The table shows the number of correctly routed prompts out of 72 after all tasks were installed, for the first split audited with native model hooks.

| Support check | GPT-2 | Qwen |
| --- | ---: | ---: |
| Earlier small bank | 4 | 17 |
| Expanded bank | 6 | 12 |
| After template projection | 0 | 13 |
| After projection, relative to background | 26 | 24 |

Relative support accepted 22–28 task prompts in GPT-2 and 23–25 in Qwen across the three splits. The comparison with the projected distance isolates the effect of subtracting background distance in those projected coordinates. This experiment does not test whether projection is needed for that gain.

All new support checks rejected all 60 future-task prompts when only opposites was installed, across the three splits and both models. The three audited checks produced zero full-vocabulary KL on both unrelated sets at both stages. GPT-2's relative check also rejected all valid opposites prompts at the first stage. The trade-off remains substantial, with most valid prompts unedited after all three tasks were installed. Results cover these checkpoints and handwritten template banks.

## Reproduce locally

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
python visuaml-client/voxel-replay/tools/evaluate_local_query_paraphrase_support.py --reload
```

[All splits, routes, and native model outcomes](../visuaml-client/voxel-replay/evidence/local-query-routing-paraphrase-support.json)

The [relative-support ablation](LOCAL_QUERY_RELATIVE_ABLATION.md) adds the raw-relative control and tests paired task prompts and quoted copies of the same text.
