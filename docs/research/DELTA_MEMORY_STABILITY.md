# How a gated memory forgets perturbations

For the fixed-input recurrent delta update studied in [the write-order analysis](DELTA_WRITE_ORDER.md), compare two memory states `S` and `S + Δ` under the **same** key `k`, value `v`, write strength `β` and decay `d`. The difference after one write is exactly

```text
Δ_next = d (I − β k kᵀ) Δ.
```

The value cancels because both states receive the same value. Expanding the squared Frobenius norm gives

```text
||Δ_next||² = d² [||Δ||² − β (2 − β ||k||²) ||kᵀ Δ||²].
```

For nonnegative `β` satisfying `β ||k||² ≤ 2`, the write does not increase the difference before the decay factor. If also `0 ≤ d ≤ 1`, it is nonexpansive. The key-aligned component is multiplied by `d (1 − β ||k||²)`, whereas key-orthogonal components are multiplied by `d`. For key dimension greater than one, the exact worst-case Euclidean operator gain is `|d| max(1, |1 − β ||k||²|)`; in dimension one there is no orthogonal component, so it is `|d| |1 − β ||k||²|`. The product of per-step gains is a conservative bound on a fixed sequence. It can be much looser than the actual directional change.

Qwen3.5's tested PyTorch implementation uses a sigmoid write gate, normalized keys and an exponential of a nonpositive decay log. In exact arithmetic these obey the sufficient conditions above. This does not make the entire transformer nonexpansive: other components can amplify differences, and future keys, gates or inputs may themselves change. The algebra assumes the same write operands in both trajectories.

## Local replay using pretrained activations

The [experiment](../../visuaml-client/voxel-replay/tools/bench_qwen35_delta_stability.py) captured 16 future write operands after a four-token prefix from three new texts, in recurrent layers 0, 8 and 16 of Qwen3.5-0.8B Base. For each of 16 heads, it inserted a small rank-one memory perturbation either parallel or orthogonal to the **first future key**, then held the captured stream fixed. This choice uses future information to construct a diagnostic direction; it is not a deployed prediction method. Each of the 144 head/text/layer cases supplied both directions, for 288 trajectories.

In the float64 analytical replay, the median final-to-initial perturbation norm was 0.109 for initially aligned perturbations and 0.804 for initially orthogonal ones. At the first write the respective medians were 0.389 and 0.977. The aligned perturbation had the smaller final norm in all 144 paired cases. All measured analytical norms stayed within the cumulative bound up to 1.67e-16 numerical error. This does not imply all orthogonal perturbations persist: later keys can rotate the relevant direction, and the range of final fractions across both groups was approximately 5.1e-36 to 0.994.

For an independent implementation check, the experiment also ran the actual float32 recurrent kernel twice from the unperturbed and perturbed states on each captured stream. The largest coordinate difference between its final-state difference and the float64 analytical prediction was 1.46e-6. The worst-case gain helper was independently checked against numerical SVD on 60 random matrices, including one-dimensional cases and strengths outside the nonexpansive range. [Replay receipt](../../visuaml-client/voxel-replay/evidence/local-qwen35-delta-stability.json) · [Gain helper](../../visuaml-client/backend/visuaml/fast_weights/delta_stability.py) · [Tests](../../visuaml-client/voxel-replay/tools/test_delta_stability.py)

These observations concern one checkpoint, three short hand-written texts, selected layers and a 16-token frozen operand sequence. Heads and directions within a text are correlated. They do not establish long-run retention, natural activation changes, model accuracy or behavior when an intervention changes later write operands. The kernel check concerns its internal state, not full-model continuation logits.

## Perturbations in the full model under forced tokens

A [follow-up](../../visuaml-client/voxel-replay/tools/bench_qwen35_live_delta_stability.py) inserts the two diagnostic directions into an already populated Qwen3.5 cache and then executes the **full model** for eight identical forced continuation tokens in the original and perturbed runs. It uses two new texts, a 12-token prefix, layers 0, 8 and 16, and heads 0 and 7: 12 head/text/layer cases with aligned and orthogonal perturbations, or 24 trajectories. As above, the first future key is used to choose the directions, so these are diagnostic, not prospective edits. Initial perturbations have norm 0.1 before float32 storage; the prediction uses the actual stored difference after rounding.

For these forced-token runs, all captured queries, keys, values, decay logs and write strengths at the intervened layer matched their corresponding native tensors exactly at recorded float32 precision. Thus the fixed-operand premise was observed in these cases, rather than assumed. The analytical trajectory's largest per-coordinate discrepancy from the actual targeted memory difference was 5.79e-7; the largest observed norm above the cumulative analytical bound was 4.92e-9, consistent with finite-precision effects. Median final-to-initial state norms were 0.115 for the aligned direction and 0.720 for the orthogonal direction. The aligned final norm was smaller in 11 pairs; in the remaining pair both had rounded to zero.

The full-model output distributions nevertheless changed. Across 192 forced steps, total variation ranged from 7.78e-7 to 0.0523; the median of each trajectory's maximum was 0.00176 for aligned and 0.0133 for orthogonal perturbations. At least one step-to-step increase in total variation occurred in every trajectory, despite the targeted-state contraction. The greedy token at each observed step agreed in all cases, but the runs always consumed the same forced token regardless of that choice. These results do not establish what would happen during free generation, where choices can diverge and future operands need not remain matched, or on downstream task accuracy. They use one checkpoint, two texts and selected heads; the measurements are not independent model or population estimates. [Live replay receipt](../../visuaml-client/voxel-replay/evidence/local-qwen35-live-delta-stability.json)
