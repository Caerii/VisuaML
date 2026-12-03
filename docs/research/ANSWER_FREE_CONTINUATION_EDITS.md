# Can a cache edit survive an answer-free continuation?

The [generated-continuation experiment](GENERATED_CONTINUATION_EDIT_GUARDS.md) showed that a model can echo the new code while losing the old archive answer. Here the primary endpoint is exact recall of the replacement notebook code, the original archive code, and the country after new text that never contains the replacement. The raw record flags any exposure in the intervening tokens. A contaminated read counts as a failure at the endpoint.

## Interventions

Start from a clean cache. Refit a patch to the same attention heads and the same number of key/value records in each edit arm. The ordinary placement writes the two old notebook token positions. The recent placement uses the final two tokens of the original distractor. It relocates only the positions and keeps the selected layers, heads, and fields fixed.

- Immediate notebook fits the original notebook positions on the direct questions.
- Robust notebook uses the same positions and jointly fits the direct questions and one neutral intervening sentence.
- Robust recent uses the same objectives with the recent positions.

All three use the same Frobenius dose cap of 46, step radius of 9, five-round limit, and the same proposal acceptance rule. Optimize the exact full-vocabulary next-token margins on teacher-forced answer branches. The solver linearizes the weakest margin for each answer token across fitting contexts and computes a minimum-norm step. The linear system requests zero change in consistently positive guard margins. A native line search requires positive margins wherever the baseline was safely positive. Native greedy replay evaluates the selected patch, independently of the teacher-forced optimizer. Fitting two contexts charges the larger native batch, so matched step limits do not imply matched wall time.

Two cases reuse the earlier notebook protocol. Two comparison cases use the earlier distinct-archive protocol, where the archive value differs from both the old and new notebook values. The run logs exclusions if token boundaries change or the native clean model fails its eligible direct reads. The fixed evaluation suite has four held-out answer-free continuations. An additional cue lets each arm generate up to eight tokens before the exact recall probes. Rebuilding the full context with the replacement and leaving the original cache unchanged are reference conditions. The two previously saved patches provide an additional check on the protocol that originally passed direct recall.

## Results

Three of four cases passed clean eligibility. Mexico recalled the original archive and the country but failed to produce the original notebook code, so it could not establish that the edit repaired previously correct notebook behavior. The full receipt keeps that exclusion. No arm exposed the answer in its intervening text in these runs.

| Arm | Direct joint | Held-out replacement | Held-out old answers | Held-out joint | Joint after free generation |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unmodified cache | 0/3 | 0/12 | 10/12 | 0/12 | 0/3 |
| Immediate notebook | 1/3 | 1/12 | 8/12 | 1/12 | 0/3 |
| Robust notebook | 1/3 | 2/12 | 8/12 | 2/12 | 0/3 |
| Robust recent | 2/3 | 5/12 | 10/12 | 3/12 | 1/3 |
| Rebuilt from corrected text | 1/3 | 7/12 | 8/12 | 4/12 | 2/3 |
| Previously saved patch, two cases only | 2/2 | 3/8 | 8/8 | 3/8 | 1/2 |

In Chile, the recent placement produced the full replacement on all four held-out continuations. It kept both old answers on two, and kept both after its own answer-free generation. The original notebook placement failed to produce the replacement on all four. The clean control, which never saw the new code, also failed to produce it on all four. This is evidence that the recent placement transmitted the replacement across novel text on that cache. Its joint failures came from forgetting the country in one branch and the archive in another. The gain over robust notebook placement depended on this case. On the two cases shared with the saved patches, recent placement passed one of eight jointly and the saved patches passed three.

Both robust fits took longer than direct fitting. Median optimizer times across three cases were 23.4 s for immediate notebook, 53.2 s for robust notebook, and 69.0 s for robust recent. The dose cap matched but the realized doses differed. The median edit norms were 13.6, 13.2, and 19.9 respectively. The experiment supports placement as a candidate to validate on more distinct-archive cases at a matched realized dose.

## Where the failure occurred

The first target token sharply separated the two saved cases. With the robust notebook placement, Switzerland produced the first token on three of four held-out continuations and the full code on two. Serbia missed the first token on all four. The recent placement also reached the Swiss first token on three but completed the code only once. Even a positive first-token margin can leave the full answer wrong.

## Optimizer pilot

The first run used an aggregate gradient direction with a guard penalty. On Switzerland, the immediate edit improved the first target margin from -9.44 to -3.63 while one archive margin fell from 2.75 to 0.44. The next proposed steps could not improve the objective while protecting that old answer. This failed the direct positive control, which a previously saved patch had passed. The pilot stopped after the complete Swiss comparison, and the follow-up uses the explicit guard-constrained step above. [Pilot receipt](../../visuaml-client/voxel-replay/evidence/local-qwen-answer-free-pilot.json)

## Reproduce

Use the local Qwen3.5-0.8B Base checkpoint and a Python environment that can import the VisuaML backend. Run from the voxel replay directory.

```powershell
python tools/bench_qwen_answer_free_edits.py $qwen evidence/local-s-attention-code-edit.json evidence/local-x-portable-cache-address.json $registry answer-free.json
```

[Complete native run and exact readouts](../../visuaml-client/voxel-replay/evidence/local-qwen-answer-free-edits.json)