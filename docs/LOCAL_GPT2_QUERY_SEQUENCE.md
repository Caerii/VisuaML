# Can an attention edit retain earlier tasks?

The [single-update experiment](LOCAL_GPT2_QUERY_PROTECTION.md) found that an update chosen to leave certain calibrated predictions unchanged caused much less drift on unrelated prompts. This study makes three edits in sequence. Its question is whether a later edit can preserve gains made by earlier ones.

## What is learned

In one frozen GPT-2 checkpoint, each update adds a shared vector to the last token's query in the final attention block. Each stage gets 24 gradient steps and an update norm of at most 4. The updates add together. The model sees the current task's training examples during fitting. Previous examples are used only to construct protections in the two task-specific arms.

The three tasks compare the margin between two candidate next tokens. The names task predicts a recipient from a short sentence. The capitals and opposites tasks compare a correct answer against a distractor drawn from another item in the same split. Candidate order is counterbalanced. The test sets use new items and new templates. The experiment runs the order names → capitals → opposites and its reverse. A separate audit checks the full next-token distribution on 16 unrelated prompts. The 10 guard prompts and 16 audit prompts exclude the overlapping capital and opposite prompts from the preceding study.

## Four ways to add an update

- Free updates fit the current task.
- Generic protection excludes directions that would immediately change calibrated next-token odds on unrelated prompts.
- Frozen task protection adds directions that would change earlier training margins, measured once at the original model.
- Refreshed task protection measures those earlier margin directions again at the current cumulative edit before fitting each new task. The generic protection stays fixed in both task-specific arms.

The distinction is local. Suppose the earlier scores are `r(w)`, the current cumulative edit is `w`, and the next step is `δ`. If `J(w)δ = 0`, then the linear term in the earlier scores' change vanishes at the place the update actually starts. If the Jacobian is Lipschitz with constant `L` along the step, integrating the change in the Jacobian bounds the remainder by `L ||δ||² / 2`. A constraint measured at zero can leave an extra first-order term `[J(w) − J(0)]δ`. The experiment measures finite changes and does not estimate `L`.

All held-out scores come from live model hooks. The runner checks the cached readout against the full forward pass and records the margin movement on previous training examples. This provides a check on the calibrated behavior separately from held-out retention.

## Results

The unedited model answered 48/48 names, 12/12 capitals, and 11/12 opposites correctly. The name, capital, and opposite losses were 0.03102, 0.01981, and 0.17522 respectively. All final runs retained those same correct counts. Their changes in loss reflect how far apart the candidates' scores were.

The table measures forgetting as final loss minus loss immediately after learning a task. Positive values indicate a loss of the earlier gain. Negative values indicate continued improvement. The task learned last is omitted.

| Update policy | Names first | Capitals second, names first | Opposites first | Capitals second, opposites first |
| --- | ---: | ---: | ---: | ---: |
| Free | +0.01321 | −0.00008 | +0.00724 | +0.00534 |
| Generic protection | +0.00432 | −0.00016 | −0.00067 | +0.00215 |
| Frozen task protection | +0.00028 | +0.00004 | +0.00108 | +0.00044 |
| Refreshed task protection | +0.00043 | −0.00017 | −0.00130 | +0.00028 |

Refreshing reduced finite training-margin movement by 2.3× to 5.3× compared with frozen protection on all six earlier-task comparisons. For example, learning names last moved the earlier capital margins by 0.031 logits RMS with refreshing, 0.095 with frozen protection, and 1.58 with the free update. Better preservation on the calibration examples did not translate into a uniformly better held-out result. Frozen protection retained the first names gain slightly better. The free policy also acquired stronger gains on some current tasks, including the last opposites stage.

Refreshing gave final mean full-vocabulary KL of 0.000773 and 0.000862 on the unrelated audit across the two orders. These were 9.2× and 10.4× lower than the corresponding free runs. Generic protection and frozen protection also reduced this drift. The comparison uses one checkpoint, three short tasks, and two orders. The opposite and capital test sets each repeat six items across two templates.

## Reproduce locally

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
python visuaml-client/voxel-replay/tools/evaluate_local_gpt2_query_sequence.py --reload
```

[Raw stages, retention, and full-vocabulary movement](../visuaml-client/voxel-replay/evidence/local-gpt2-query-sequence.json)

The [within-task correction study](LOCAL_GPT2_QUERY_CORRECTION.md) tests whether reducing finite drift on the protected examples improves held-out retention.

The [Qwen replication](LOCAL_QWEN_QUERY_SEQUENCE.md) tests the same sequential protocol on grouped-query attention with rotary positions.
