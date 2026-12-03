# Richer guard projection: fit improves, transfer criterion still fails

The [protocol and runner](RICH_GUARD_PROJECTION_PROTOCOL.md) were committed as `6a8fd75` before this run. The richer fit-only projection removes the span of four clean top-five logit differences on each of two fit guards. The oracle projection also uses the same measurements on both evaluation guards; it is a privileged in-sample reference, not a held-out result. Each projected direction is renormalized to the same 1% memory norm as the transferred and random controls, but is generally higher rank.

| Arm | Median target margin change | Target margin increased | Target greedy answer correct, before → after | Median evaluation-guard TV | Evaluation guard top-token changes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Transferred | +0.357 | 8/8 | 4/8 → 3/8 | 0.05416 | 1/16 |
| Prior two-margin projection | +0.337 | 8/8 | 4/8 → 3/8 | 0.05416 | 1/16 |
| Rich fit-only projection | +0.304 | 8/8 | 4/8 → 3/8 | 0.04952 | 0/16 |
| Privileged all-guard projection | +0.288 | 8/8 | 4/8 → 3/8 | 0.02311 | 0/16 |
| Random rank-one | +0.00084 | 4/8 | 4/8 → 4/8 | 0.00100 | 0/16 |

The rich fit-only arm retained the preregistered target-margin gain, but **failed the joint criterion**: its evaluation-guard median TV of 0.04952 was above half of the unprojected value, about 0.02708. The privileged all-guard reference fell below that numerical threshold while retaining target-margin gain, but it was fitted on the very guards being scored and therefore does not demonstrate transfer or safe retention. Both projected arms lost one target first-token answer that had already been correct. The evaluation guards' baseline greedy tokens were not their named answers.

Fit-guard median TV fell from 0.04370 unprojected to 0.02445 with the rich fit-only projection. On the evaluation guards separately, median TV changed from 0.10666 to 0.08689 for banana and from 0.03240 to 0.03251 for the number prompt. This suggests a gap between fitting selected guard-output directions and protecting other distributions on this fixture; it does not prove a general limitation or impossibility. The banana prompt had been inspected in prior work, so it is held out only from the fit. The four facts also repeat the earlier fixture.

The fitted guard subspaces had ranks 2, 8 and 16 for the two-margin, rich fit-only and all-guard projections at both layers. Median source-direction norm retained before renormalization was 0.990, 0.934 and 0.847 respectively. All no-edit shams and gradient-forward parity checks were exact at recorded precision; the unprojected and two-margin target results exactly reproduced the preceding pilot. These are eight correlated fact/layer cases, one checkpoint and two evaluation guard prompts, with one random direction per case. They measure first-token distributions and one fixed factual contrast, not task accuracy, long-term retention, unseen-fact generalization or compute cost. [Receipt](../../visuaml-client/voxel-replay/evidence/local-qwen35-rich-guard-projection.json)
