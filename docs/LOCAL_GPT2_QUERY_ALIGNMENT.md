# Choosing protection for the next query update

The [calibration coverage experiment](LOCAL_GPT2_QUERY_COVERAGE.md) compared which previous examples to protect. Its gradient-diversity selector reduced drift for some tasks, but it missed important cases. This follow-up chooses examples using the planned direction of the next update.

## How selection works

Consider a tentative update `u`. After subtracting directions already protected, an old prompt's score slope gives a new unit direction `g`. Adding that direction to the protected space removes `g ⟨g,u⟩` from the tentative update. The removed squared norm is `⟨g,u⟩²`. Choosing the largest absolute dot product therefore removes the most squared norm in one greedy selection. After each choice, both the tentative update and the candidate slopes are projected into the remaining space.

The rule measures overlap with the planned step. It does not minimize the old task's loss directly. It may remove useful directions for the current task. Also, once the constraints change, the optimizer can choose a different update from the original plan.

## Local comparison

The runner uses the same frozen GPT-2 checkpoint, three tasks, two task orders, generic guard, and expanded banks as the previous coverage experiment. It compares:

- Eight rows sampled evenly from the original training examples.
- Eight rows chosen for gradient diversity from the paraphrase bank.
- Eight rows chosen from the same bank by overlap with the first descent direction for the current task.
- Eight rows chosen from the same bank by overlap with a pilot update fitted for 24 steps under the generic guard.

The pilot is discarded after selection. The final update always receives the original 24 fitting steps and norm budget. The pilot policy spends an extra fitting pass. Each policy adds exactly eight protected directions per earlier task. The two existing controls are rerun and checked against their previous receipts.

The held-out audit records both the local prediction `Jδ` for the actual final step and measured finite margin movement. Neither is used to choose examples or fit the update. The final scores are measured using live GPT-2 hooks.

## Results

All arms reached the same update norm and the same protection ranks of 70, 78, and 86. The table shows finite margin movement on earlier tasks during the final stage. Lower movement means the latest edit kept those margins closer to their values just before that edit.

| Earlier task and order | Original | Diverse | First gradient | Pilot update |
| --- | ---: | ---: | ---: | ---: |
| Names, names first | 0.1035 | 0.0904 | 0.0628 | 0.0611 |
| Capitals, names first | 0.0405 | 0.0674 | 0.0557 | 0.0789 |
| Opposites, opposites first | 0.0750 | 0.0564 | 0.0588 | 0.0460 |
| Capitals, opposites first | 0.1257 | 0.1877 | 0.1586 | 0.1201 |

Across both stages and orders, selecting from the first gradient reduced drift in four of six comparisons with the original selector. Pilot selection reduced it in five of six. Both aligned selectors increased the final task's held-out loss in both orders. For example, the final opposites loss was 0.14090 with the original selector and 0.14368 with the pilot selector.

The local prediction was close in some cases and missed part of the change in others. Pilot selection predicted 0.1212 logits RMS of capitals movement in the last reverse-order step, compared with 0.1201 measured. In the first forward-order capitals update, the original selector predicted 0.2035 logits RMS of names movement, compared with 0.2928 measured. The experiment confirms that selection for the planned update can improve retention on some prompts. It gives no uniform advantage in held-out loss, and the pilot requires additional fitting work.

## Reproduce locally

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
python visuaml-client/voxel-replay/tools/evaluate_local_gpt2_query_alignment.py --reload
```

[Selected rows, movement predictions, and held-out scores](../visuaml-client/voxel-replay/evidence/local-gpt2-query-alignment.json)
