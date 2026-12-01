# Separating background comparison from template projection

The [paraphrase support study](LOCAL_QUERY_PARAPHRASE_SUPPORT.md) routed more valid prompts when it compared task distance with background distance. It used that comparison only after removing a fitted template subspace. This experiment adds the missing control and tests whether the router distinguishes a task request from the same words quoted as text.

## Four ways to score support

The comparison crosses two choices. Use the raw normalized residual features or first remove the template subspace. Use absolute distance to the task reference bank or subtract distance to the background. All four arms use the same reference bank, item splits, cutoff of 0.20, and underlying incremental route. The previous three arms are checked against their recorded routes on the original evaluation prompts.

## Matched endings

For each of the three task families, choose four held-out task prompts at evenly spaced positions in the test list. Give their exact decoded text a prefix that asks the model to quote or copy the fragment without completing it. These 12 controls should receive no task edit. The original 12 prompts should receive the corresponding edit. We count a pair as correct only if both decisions are correct. Refusing all prompts cannot improve the pair score.

The prefixes and negative examples are held out from fitting and calibration. This is a test of how the edit router responds to the instruction around a task-shaped suffix. It does not score whether the model follows the copying instruction token by token. The live audit measures drift from the unedited continuation distribution on those prompts.

## Results

| Model, first split | Support score | Correct task routes out of 72 | Quoted fragments edited out of 12 | Correct matched pairs out of 12 |
| --- | --- | ---: | ---: | ---: |
| GPT-2 | Score gap only | 72 | 12 | 0 |
| GPT-2 | Raw distance | 6 | 0 | 2 |
| GPT-2 | Projected distance | 0 | 0 | 0 |
| GPT-2 | Raw relative distance | 32 | 2 | 1 |
| GPT-2 | Projected relative distance | 26 | 2 | 0 |
| Qwen | Score gap only | 72 | 12 | 0 |
| Qwen | Raw distance | 12 | 1 | 3 |
| Qwen | Projected distance | 13 | 2 | 2 |
| Qwen | Raw relative distance | 15 | 0 | 1 |
| Qwen | Projected relative distance | 24 | 1 | 2 |

Background comparison increased ordinary task acceptance over the matching absolute-distance arm in all splits and both models. In GPT-2, raw relative support accepted more correct routes than projected relative support in all three splits. In Qwen, projection helped in two splits and hurt in the other. The best matched-pair counts across the gates and splits were 2/12 for GPT-2 and 4/12 for Qwen. All four gates still blocked every future-task edit in the opposites-only stage.

On the quoted audit in the final stage, the score-gap router changed the most probable token on four GPT-2 prompts. Raw relative support changed none. Its mean full-vocabulary KL was 0.00340 versus 0.10331 for the score-gap policy. In Qwen the raw relative policy left all quoted distributions unchanged in the native audit, versus 0.03068 mean KL with the score-gap policy. The low pair scores show that avoiding false edits and recognizing the corresponding real tasks remain separate problems in this setup.

## Reproduce locally

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
python visuaml-client/voxel-replay/tools/evaluate_local_query_relative_ablation.py --reload
```

[Pair identities, stage counts, and native model audits](../visuaml-client/voxel-replay/evidence/local-query-routing-relative-ablation.json)

The [instruction-probe experiment](LOCAL_QUERY_INSTRUCTION_PROBE.md) fits the distinction between answering and quoting separately from the topic router.
