# Is the target-TV cap compatible with correction?

The [protocol](TARGET_TV_FEASIBILITY_PROTOCOL.md), [library function](../../visuaml-client/backend/visuaml/fast_weights/distribution_bounds.py) and runner were committed as `b692616` before this post-hoc audit. We reproduced the original winner and clean target margin for all eight prompts in the earlier [contextual-edit experiment](QWEN2_CONTEXT_GUARDED_EDITS_RESULTS.md). All recorded margins reproduced exactly at recorded precision; no previously target-correct candidate violated its computed bound beyond the declared tolerance.

| Prompt case | Clean target probability | Clean winner probability | Minimum TV to make target a maximizer | 0.05 cap feasible? |
| ---: | ---: | ---: | ---: | --- |
| 0 | 0.02014 | 0.12272 | 0.05962 | No |
| 1 | 0.01408 | 0.06810 | 0.02893 | Not ruled out |
| 2 | 0.11464 | 0.12674 | 0.00605 | Not ruled out |
| 3 | 0.01641 | 0.12577 | 0.05944 | No |
| 4 | 0.01634 | 0.15242 | 0.06804 | No |
| 5 | 0.00826 | 0.16671 | 0.08732 | No |
| 6 | 0.02393 | 0.20045 | 0.08826 | No |
| 7 | 0.08495 | 0.18352 | 0.04928 | Not ruled out |

For **five of eight prompts**, no probability distribution within TV 0.05 of the clean distribution can make the requested token a maximizer, in exact arithmetic. Therefore the previous policy's low correction rate was partly caused by an internally incompatible evaluation criterion, not just a weak edit. This does not explain every rejection: of the 37 prior target-correct candidates, four belonged to the five infeasible prompts and 33 belonged to the three prompts where the cap did not rule out a correction. Of those 33, only one met the cap. Feasibility does not mean the chosen edit can attain the theoretical optimum.

The exact-arithmetic result follows by raising the target probability to a threshold and lowering every competitor above it to that threshold. The least transferred mass is both the resulting TV and a lower bound on any distribution that makes the target a maximizer. Multiple competitors can make this bound tighter than comparing only the original winner. Strictly winning may require an arbitrarily small amount above the tie's infimum. Our bisection uses ordinary floating point; the displayed numbers and 1e-8 comparison margin are empirical, not outward-rounded certificates.

This audit concerns a single next-token distribution and the prior eight prompts. It does not establish an appropriate guard threshold, quantify effects on old tasks, or demonstrate a useful edit. A follow-up should avoid constraining the target distribution in a way that makes its desired change impossible, and separately evaluate protected behaviors.

Reproduce from `visuaml-client/voxel-replay`, with the compatible isolated Transformers environment and local backend on `PYTHONPATH`, using `python -m unittest discover -s tools -p test_distribution_bounds.py` and `python tools/bench_qwen2_target_tv_feasibility.py <checkpoint> evidence/local-qwen2-context-guarded-edits.json <output>`. The [receipt](../../visuaml-client/voxel-replay/evidence/local-qwen2-target-tv-feasibility.json) contains full-precision bounds and replay checks.
