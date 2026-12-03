# Fixed-objective transfer: margin gain with collateral effects

The [protocol and runner](FIXED_OBJECTIVE_TRANSFER_PROTOCOL.md) were committed as `aac2529` before this local experiment. Four country/capital contrasts were evaluated on a source phrasing and a different target phrasing, with the same correct-versus-rival token pair on both. All candidate tokens were single tokens and aligned with the source and target prompts. The unrelated banana-color guard's ` yellow` token was also independently checked for prompt-boundary alignment. Eight cases below are four target prompts crossed with layers 8 and 16; they are not eight independent facts.

| Target-relative dose | Arm | Positive target-margin change | Median target-margin change | Greedy answer correct, before → after | Guard top token changed |
| --- | --- | ---: | ---: | ---: | ---: |
| 1% | Transferred source direction | 8/8 | +0.357 | 4/8 → 3/8 | 1/8 |
| 1% | Target-local gradient | 8/8 | +0.525 | 4/8 → 5/8 | 1/8 |
| 1% | Random rank-one | 5/8 | +0.00065 | 4/8 → 4/8 | 0/8 |
| 5% | Transferred source direction | 4/8 | +0.577 | 4/8 → 3/8 | 2/8 |
| 5% | Target-local gradient | 8/8 | +1.944 | 4/8 → 4/8 | 2/8 |
| 5% | Random rank-one | 4/8 | −0.00014 | 4/8 → 4/8 | 0/8 |

At 1%, the transferred direction increased the fixed correct-minus-rival margin more than the matched random direction in all eight pairs. This differs from the earlier [different-objective pilot](DELTA_MEMORY_STABILITY.md#does-a-sensitive-direction-transfer-to-another-prompt), where source and target contrasts were chosen independently. The two pilots differ in prompts and objective as well as sample, so they do not isolate the cause of the difference. Source/target rank-one direction cosines were positive in all eight fixed-objective cases, ranging from 0.332 to 0.815 with median 0.648. At 5%, the transferred margin fell in four cases, showing that a locally favorable direction need not remain favorable at a larger dose.

The margin is only a two-token contrast. The baseline correct capital outranked the selected rival in all eight cases, yet it was the greedy token in only four. On the other four, a third token was greedy. At 1%, the transferred edit changed one previously correct first token away from the correct capital and fixed none. These counts are not full-answer accuracy or evidence that the model learned a new fact.

The guard measures distribution drift under separately applying each direction to the banana-color cache at the same relative norm; it is not a router or a complete old-task suite. At 1%, the median guard total-variation distance was 0.1067 for transferred, 0.0988 for target-local and 0.00228 for random. The unedited guard's greedy token was ` a`, not ` yellow`; consequently its top-token changes cannot be described as forgetting a previously correct answer. The probability assigned to ` yellow` both increased and decreased across the transferred cases. At 5%, the median transferred guard TV rose to 0.326. Both doses and all directions used matched relative norms, but the transferred and local arms required gradient computation and SVD; runtime and break-even were not measured.

All no-edit target replays and source/target gradient-forward comparisons matched ordinary inference exactly at recorded precision. The source-selected direction did not use target gradients; those were computed solely for the local reference and analysis. This is one Qwen3.5 checkpoint, four manually chosen facts, two selected layers and one random direction per case. It tests paraphrases of the **same** facts, not unseen facts, models or independently measured retention. No safe continual-learning claim follows. [Machine-readable receipt](../../visuaml-client/voxel-replay/evidence/local-qwen35-fixed-objective-transfer.json)
