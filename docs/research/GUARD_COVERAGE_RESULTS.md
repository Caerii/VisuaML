# More guard coverage narrowly met a small pilot criterion

The [protocol and runner](GUARD_COVERAGE_PROTOCOL.md) were committed as `6d5429a` before the run. The runner fits top-five logit-difference gradients on either two or eight fixed guard prompts, projects the source-selected recurrent edit away from the resulting subspace, and renormalizes it to a 1% state-relative norm. Four additional guard prompts are excluded from those two fits. The privileged oracle also fits those four evaluation guards and is an in-sample reference. The four target facts repeat the earlier experiment.

| Arm | Median target margin change | Target margin increased | Target greedy answer correct, before → after | Median evaluation-guard TV | Evaluation guard top-token changes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unprojected transfer | +0.357 | 8/8 | 4/8 → 3/8 | 0.02970 | 1/32 |
| Two-fit-guard projection | +0.304 | 8/8 | 4/8 → 3/8 | 0.02403 | 0/32 |
| Eight-fit-guard projection | +0.278 | 8/8 | 4/8 → 4/8 | 0.01474 | 0/32 |
| Privileged all-guard projection | +0.232 | 8/8 | 4/8 → 4/8 | 0.00881 | 0/32 |
| Random rank-one | +0.000056 | 6/8 | 4/8 → 4/8 | 0.00078 | 0/32 |

The eight-guard arm **narrowly met** the preregistered numerical joint criterion: median target-margin gain exceeded both +0.05 and the random median, and evaluation-guard median TV `0.0147366` was below half the unprojected median `0.0148478`. The gap is only about `0.000111` TV. No uncertainty interval or robustness to new models is established; a small change in these few correlated cases could change the pass/fail outcome. The two-fit arm did not meet the 50% drift threshold. The oracle used the evaluation guards during fitting and cannot establish held-out transfer.

For the eight-guard arm, median TV by evaluation prompt was 0.01373 for lemon, 0.01224 for the opposite of night, 0.01845 for the number after eight, and 0.01298 for frozen water. Only two of those four prompts had the specified answer as the original greedy token; neither of those two lost that token in the eight fact/layer cases. This is a narrow first-token retention observation, not a comprehensive old-task result. The lemon text was found in an older GPT-2 experiment after the protocol commit; it was excluded from the Qwen projection fit, but should not be called wholly unseen to the project.

The eight-fit subspaces had rank 32 at each layer; the two-fit and oracle subspaces had ranks 8 and 48. The eight-fit projection retained a median 0.771 of the source-direction norm before renormalization, range 0.638–0.865. Projected edits can have higher matrix rank and require more gradient computation than the rank-one controls. No runtime or break-even cost was measured. The target margin measures only the selected correct-versus-rival token contrast, and the arm did not add any previously missing correct greedy answer. The random control produced much less evaluation-guard drift but also essentially no target-margin gain.

All target and guard no-edit shams were exact, as were gradient-forward parity checks at recorded precision. The 40 arm records share four facts, two layers, four evaluation prompts and one checkpoint, with one random control per fact/layer. They do not establish full-answer improvement, unseen-fact learning, broad retention, routing, or safe continual learning. A particularly important remaining comparison is whether a smaller unprojected edit matched to the same target gain achieves similar drift reduction. [Receipt](../../visuaml-client/voxel-replay/evidence/local-qwen35-guard-coverage.json)
