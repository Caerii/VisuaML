# Routing query edits by prompt

The [sequential experiments](LOCAL_QWEN_QUERY_SEQUENCE.md) applied one cumulative query update to every prompt. Protecting prior tasks reduced some interference, with a cost to the next task. Here each task gets its own query update. A learned router chooses one update or leaves the prompt alone.

## How the router works

It reads the frozen residual vector at the last token, just before the final attention block. Each task has training examples, and unrelated calibration prompts form a fourth class. The router centers the vectors using equally weighted class centers, normalizes them, then fits a class-balanced ridge classifier. It has no access to words, token IDs, held-out prompts, or an evaluation label at inference. The selective policy returns no edit when the top two class scores are less than 0.10 apart. The threshold is fixed for this experiment.

Each task's update starts at zero and uses the same 24 steps and query norm budget of 4. The global control uses the sum of those updates, rescaled to norm 4, on every prompt. The oracle selects the correct task update and leaves unrelated prompts unchanged. The learned policies use either the highest-scoring route or the selective rule. Every scoring run uses a live model hook.

The router observes a state before the query edit. For frozen router weights and a fixed route, changing one stored update cannot change predictions for an input routed to a different slot. The potential interference moves to incorrect routing, ambiguous prompts, and changes to the router itself. The experiment fits the router once using the available training classes.

## Generalization checks

The test evaluates GPT-2 and Qwen on the same held-out names, capitals, and opposites prompts. The unrelated audit includes both the existing 16 prompts and nine additional prompts using words like “capital,” “opposite,” and names without asking the corresponding learned task. The latter checks whether task-like wording can falsely activate an edit. The audit compares full next-token distributions. For each prompt where the selective router declines an edit, the runner checks that its full distribution is bit-identical to the original.

## Results

| Model | Task | Correct routes | Global update loss | Routed update loss |
| --- | --- | ---: | ---: | ---: |
| GPT-2 | Names | 48/48 | 0.02439 | 0.01005 |
| GPT-2 | Capitals | 6/12 | 0.00660 | 0.00248 |
| GPT-2 | Opposites | 12/12 | 0.14904 | 0.12418 |
| Qwen | Names | 48/48 | 0.00167 | 0.00082 |
| Qwen | Capitals | 12/12 | 0.00135 | 0.00130 |
| Qwen | Opposites | 12/12 | 0.15364 | 0.14586 |

The six missed GPT-2 capital prompts received no edit. No prompt received the update for an incorrect task. The highest-score and selective policies returned identical routes on these samples, so this experiment measured no benefit from the extra threshold. Routed loss improved over the global update in each model and task. Qwen matched its oracle. GPT-2 matched its oracle for names and opposites, while the oracle achieved 0.00197 loss on capitals. The two-choice correct counts stayed at 48/48, 12/12, and 11/12 for both models.

Both models left all 25 unrelated distributions bit-identical to the original. The global update changed the top predicted token on one keyword prompt in each model. Its mean full-vocabulary KL on the keyword set was 0.00196 in GPT-2 and 0.000413 in Qwen. Both learned policies had zero KL on this audit. The prompts are hand-authored and the router was fitted jointly to three fixed labels. The experiment does not establish behavior on mixed requests, unfamiliar task families, or updates to the router itself.

## Reproduce locally

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
python visuaml-client/voxel-replay/tools/evaluate_local_query_routing.py --reload
```

[Routing counts, task scores, and full-vocabulary audits](../visuaml-client/voxel-replay/evidence/local-query-routing.json)

The [incremental experiment](LOCAL_QUERY_ROUTING_INCREMENTAL.md) installs one query route at a time and audits mistaken activation on tasks that have yet to arrive.
