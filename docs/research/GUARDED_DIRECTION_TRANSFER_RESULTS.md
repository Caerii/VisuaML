# Guard projection did not meet the joint criterion

The [protocol](GUARDED_DIRECTION_TRANSFER_PROTOCOL.md) and runner were committed as `c1d2903` before this local run. The experiment projects each source-selected direction away from two fitted guard-margin gradients, then compares the projected direction, the original transferred direction and a random direction at the same 1% relative memory norm. The projected direction is generally not rank one; the two controls are rank one.

| Arm | Median target margin change | Target margin increased | Target greedy answer correct, before → after | Median held-out-guard TV | Held-out guard top-token changes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Transferred | +0.357 | 8/8 | 4/8 → 3/8 | 0.05416 | 1/16 |
| Guard-projected | +0.337 | 8/8 | 4/8 → 3/8 | 0.05416 | 1/16 |
| Random | −0.00021 | 4/8 | 4/8 → 4/8 | 0.00202 | 0/16 |

The projected arm met the target-margin part of the preregistered criterion: its median gain exceeded +0.05 and the random median. It **failed** the guard part: the required held-out-guard median TV was at most half of the original transferred median, about 0.0271, but the observed median was about 0.0542. The table pools two guard prompts across eight correlated fact/layer cases. Separately, median TV for the banana guard was 0.1067 transferred versus 0.1013 projected; for the number guard it was 0.0324 versus 0.0331. The banana prompt was used in the preceding pilot, so it was held out from this projection fit but was not wholly unseen by the research process.

On the two fit guards, the median absolute change in the *specified two-token margins* was 0.0677 for transferred and 0.0278 for projected. This is compatible with improved protection of those selected margins, but it did not translate into the required protection of the full held-out distributions. The projection is first-order and does not guarantee finite-edit preservation. The source-direction norm retained before renormalization ranged from 0.919 to 0.999. The original transferred target-margin results exactly reproduced the earlier fixed-objective 1% run.

The held-out guards' original greedy tokens were not their specified answer tokens, so the top-token-change counts do **not** measure forgetting of correct answers. The projected arm also lost one target first-token answer that had been correct before editing. Target margin gain is only a two-token contrast; this experiment did not evaluate full answers, unseen facts, a router, costs or a broad old-task suite. All target and guard no-edit shams and the fitted/source gradient forward-parity checks matched exactly at recorded precision. The 24 arm records share four facts, two layers, two fitted guards and two held-out-from-fit guards in one checkpoint, with one random control per case. [Machine-readable receipt](../../visuaml-client/voxel-replay/evidence/local-qwen35-guarded-transfer.json)
