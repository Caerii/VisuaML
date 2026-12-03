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
