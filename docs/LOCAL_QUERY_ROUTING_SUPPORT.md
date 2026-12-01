# Requiring task evidence before applying a query edit

The [incremental router](LOCAL_QUERY_ROUTING_INCREMENTAL.md) could fit an installed task exactly and still mistake a future task for it. The score gap only says how far ahead the winner is among the available choices. This experiment adds a separate check that asks whether the prompt resembles examples of the winning task.

## The support check

For each task, use four training items to define a reference bank and two different training items to calibrate distances. The bank uses the same frozen, normalized residual features as incremental routing. The distance is one minus the cosine similarity to the nearest reference prompt. Larger distances indicate weaker support.

For a candidate prompt, count the calibration distances at least as large as the candidate's distance. Add one and divide by the number of calibration examples plus one. A low value means the prompt lies unusually far from the bank. The gate vetoes the existing router's winning edit when this value is at or below the threshold. It cannot introduce a new edit or convert an abstention into an activation.

The distance ranking is the split-conformal construction for a fixed reference set. Its usual marginal coverage argument requires exchangeability of the calibration and future examples. Here prompts share templates and held-out prompts change both items and templates. The experiment treats the rank as empirical evidence. The threshold is neither a guaranteed in-task recall nor a guarantee about unfamiliar tasks.

## What was tested

The same two local models install three routes in both orders. The runner compares the original score-gap rule with the gate at cutoffs 0.20 and 0.40. It rotates three item splits through the support calibration, with no held-out data used to choose a split or threshold. All stages track routes on installed tasks, tasks yet to arrive, and unrelated prompts.

The live model audit uses the first calibration split and threshold 0.20, fixed before seeing the results. It checks the opposites-only stage, where the original router had the largest observed false activation, and the final stage after all three routes have been installed. The entire original ridge-gap route trace is checked against the preceding experiment.

## Results

| Model and stage | Quantity | Score gap only | Support gate |
| --- | --- | ---: | ---: |
| GPT-2, opposites only | Future-task prompts wrongly edited | 41/60 | 0/60 |
| GPT-2, opposites only | Correct opposites routes | 12/12 | 0/12 |
| Qwen, opposites only | Future-task prompts wrongly edited | 60/60 | 0/60 |
| Qwen, opposites only | Correct opposites routes | 12/12 | 12/12 |
| GPT-2, all tasks | Correct routes | 72/72 | 4/72 |
| Qwen, all tasks | Correct routes | 72/72 | 17/72 |

The table uses the live-audited gate. Across all three splits and both thresholds, false activation on the 60 future tasks in the opposites-only stage was zero for both models. The best final correct-route count among the tested settings was only 15/72 in GPT-2 and 17/72 in Qwen. The live-audited gate gave zero full-vocabulary KL on unrelated prompts in both snapshots. It also removed all accepted names edits in Qwen and restored its clean held-out name loss of 0.00360, compared with 0.00082 under the original router.

Absolute distance to these small training banks rejected too many legitimate prompts with new items and templates. For capitals and opposites, each calibration split has just four prompts, so the score moves in increments of 0.20. The measured reduction in false activation came with substantial rejection of installed tasks. The results cover two checkpoints, three tasks, and these reference splits. They do not establish whether a different representation or reference set would separate the tasks better.

## Reproduce locally

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
python visuaml-client/voxel-replay/tools/evaluate_local_query_routing_support.py --reload
```

[All item splits, stages, and live model audits](../visuaml-client/voxel-replay/evidence/local-query-routing-support.json)

The [paraphrase-aware experiment](LOCAL_QUERY_PARAPHRASE_SUPPORT.md) tests whether accounting for wording changes and comparing with background examples improves that trade-off.
