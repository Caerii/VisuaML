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

## Free-greedy generation

The [next experiment](../../visuaml-client/voxel-replay/tools/bench_qwen35_free_delta_stability.py) allows each perturbed run to choose its own greedy continuation. It uses two new 12-token prefixes, recurrent head 0 at layers 0, 8 and 16, and rank-one perturbation norms 0, 0.1, 0.5 and 2.0. The direction is orthogonal to the first future key, selected with hindsight. After prefill, the unmodified model's first greedy token is shared; each run then takes up to 16 independently chosen steps, stopping at end-of-sequence. The perturbation is relative to different native memory norms: a norm of 0.1 ranged from 2.2% to 58.7% of the selected head's prefill-state norm, so it should not be treated as uniformly small.

All six zero-dose controls reproduced their native generated tokens and probability distributions exactly. Of the six cases at each nonzero dose, the generated token sequence first diverged in one at 0.1, four at 0.5 and five at 2.0. In the 0.1 case, the first divergence occurred at zero-indexed continuation step 4; the token distributions at that shared-history step had total variation 0.0165. The two continuations used different wording, but the experiment has no correctness label and does not establish that either is better. Full token IDs and decoded continuations are retained in the receipt.

While the generated input histories remained identical, the target layer's captured queries, keys, values and gates matched exactly at recorded float32 precision, and the largest coordinate discrepancy from the fixed-stream state-difference prediction was 2.69e-7. After the histories diverged, all ten divergent cases with subsequent observations showed changed operands. The maximum post-divergence total variation reached 0.9999, but it compares distributions conditioned on **different generated text** and is not an amplification estimate under a common input. These are 18 nonzero-dose trials sharing two prompts and one checkpoint, with only one selected head per layer, one direction per case and a short horizon. They do not estimate a population divergence rate, task accuracy, or free-generation behavior for other directions or models. [Free-generation receipt](../../visuaml-client/voxel-replay/evidence/local-qwen35-free-delta-stability.json)

### Random directions and relative perturbation sizes

A further [free-generation test](../../visuaml-client/voxel-replay/tools/bench_qwen35_relative_free_stability.py) avoids the future-key-selected direction. It samples one seeded random rank-one direction **before** the future rollout for each of four new 12-token prefixes and layers 0, 8 and 16, always using head 0. The same direction is reused across doses of 0%, 1%, 5% and 20% of that head's prefill-state Frobenius norm. Each run shares the unmodified model's first greedy token, then chooses its own tokens for up to 12 steps. This gives 12 correlated prompt/layer cases per dose, not 12 independently sampled models.

The zero-dose controls all matched exactly. No generated sequence diverged at 1% or 5%; one of 12 diverged at 20%, at zero-indexed step 4. Median per-case maximum total variation while input histories still matched was 0.00186, 0.00917 and 0.0340 for the three nonzero doses. These are descriptive observations for one random direction per case, not bounds on all directions or population failure rates. The shared initial token is selected before the cache edit, so the test does not evaluate changing that first choice. After a divergence, the compared model histories differ.

For each shared-history step, the experiment also compares the native top-two logit margin with the range of the **observed** logit changes. If the margin strictly exceeds that range, the original greedy winner must remain ahead of every competitor. At doses 1%, 5% and 20%, respectively 144/144, 124/144 and 86/137 shared-history steps met this sufficient condition; none of the certified steps changed winner. Another 0, 20 and 50 steps respectively kept the winner without meeting the sufficient condition. The strict inequality avoids making a tie-breaking claim. [Lean](../../visuaml-client/voxel-replay/proofs/GreedyMarginSpread.lean) checks the corresponding scalar inequality over integers; it is not a formal proof of float computations or the whole vocabulary implementation.

This margin check is **post-hoc**: it requires both the original and perturbed logits to obtain the change range. It is not an inexpensive predictor or a guarantee before executing the modified model. A useful future certificate would need independently justified bounds on those logit changes. This test also does not assess task accuracy or natural memory edits. [Relative-dose receipt](../../visuaml-client/voxel-replay/evidence/local-qwen35-relative-free-stability.json)

### A matched gradient-selected direction

Random directions are not a worst-case test. A [separate comparison](../../visuaml-client/voxel-replay/tools/bench_qwen35_gradient_vs_random.py) uses four new prefixes and head 0 at layers 0, 8 and 16. After sharing the original model's first greedy token, it differentiates the next-step clean winner-minus-runner-up logit margin with respect to that head's cached recurrent matrix. The negative outer product of the gradient's leading singular vectors is the unit-norm rank-one direction that most decreases the **local linear approximation** to this margin. It is compared with one independently sampled rank-one random direction at the same per-head relative norm. Doses are 1%, 5% and 20%; each edited run then generates greedily for up to eight steps. The direction is chosen using the current model and the clean next-step scores, not future generated tokens. It is not a global optimum for nonlinear behavior.

| Relative norm | Gradient: first-step flip | Random: first-step flip | Gradient: any divergence | Random: any divergence |
| --- | ---: | ---: | ---: | ---: |
| 1% | 6/12 | 0/12 | 8/12 | 0/12 |
| 5% | 8/12 | 0/12 | 8/12 | 1/12 |
| 20% | 8/12 | 2/12 | 9/12 | 4/12 |

At 1%, the gradient-selected edit lowered the measured winner–runner-up margin more than its random counterpart in all 12 paired cases; the median margin changes were −0.407 and approximately 0.000001 logits respectively. Median absolute errors of the gradient's linear margin-change prediction were 0.0328, 0.987 and 7.37 logits at 1%, 5% and 20%, respectively. Thus the linear model became substantially less reliable at larger doses in this sample. All no-edit replays matched their native logits and generated tokens exactly, and the special gradient forward pass matched the ordinary forward logits exactly at recorded precision.

The cache normally writes recurrent states in place, which interferes with autograd. For the **single gradient forward pass only**, this experiment bypasses recurrent cache writeback; it does not use that cache for later generation. A separate [central finite-difference check](../../visuaml-client/voxel-replay/tools/check_qwen35_cache_gradient_fd.py) on two prompts and three layers found the same sign for all six gradient-selected directional slopes, with relative error at most 8.14%. Float32 finite differences were noisy for near-zero random slopes: the maximum absolute error among those six checks was 0.0417. This check supports the selected slopes at the tested step size; it is not a proof of all gradients or a guarantee of nonlinear edits. [Gradient comparison receipt](../../visuaml-client/voxel-replay/evidence/local-qwen35-gradient-vs-random.json) · [Finite-difference receipt](../../visuaml-client/voxel-replay/evidence/local-qwen35-cache-gradient-fd.json)

These 12 prompt/layer cases are correlated and use one checkpoint, one selected head, one random direction per case and the model's own top-two-token objective. The gradient-selected arm uses a backward pass and an SVD, unlike the random control; costs were not measured. Changing a greedy token is not evidence of improved accuracy or a useful edit. The result shows why apparent stability under sampled random edits does not establish stability against deliberately selected directions.

### Does a sensitive direction transfer to another prompt?

A [follow-up](../../visuaml-client/voxel-replay/tools/bench_qwen35_gradient_transfer.py) specifies four related source/target text pairs before running. For each pair and layers 0, 8 and 16, it computes the source prompt's negative leading rank-one gradient direction for its own winner–runner-up margin, then applies that direction unchanged to the target prompt's head-0 recurrent state. It compares an independently sampled random rank-one direction and a **local-gradient reference** computed from the target prompt's margin. The local reference uses privileged target information and is only first-order optimal among unit rank-one directions; it is not a nonlinear or multi-step oracle. All arms use the same target-relative norm, 1% or 5%, and generate for up to eight greedy steps after a shared initial token. Target gradients are calculated for comparison but do not select or alter the transferred direction.

| Dose | Arm | First measured token changed | Any divergence | Median target margin change |
| --- | --- | ---: | ---: | ---: |
| 1% | Transferred | 0/12 | 1/12 | +0.00017 |
| 1% | Local gradient | 2/12 | 3/12 | −0.284 |
| 1% | Random | 0/12 | 0/12 | −0.000018 |
| 5% | Transferred | 1/12 | 7/12 | +0.00015 |
| 5% | Local gradient | 3/12 | 6/12 | −0.461 |
| 5% | Random | 0/12 | 1/12 | −0.000082 |

The transferred direction lowered the target margin in only 4 of 12 cases at 1% and 5 of 12 at 5%; it lowered that margin more than the matched random direction in 4 of 12 at either dose. Its signed cosine with the target-local rank-one direction ranged from −0.200 to 0.630, median −0.018. Thus the **intended local margin-reduction effect did not reliably transfer** in this sample. The 5% transferred arm nevertheless changed some later generated tokens: disruption of a continuation is not the same as transferring the intended effect or improving an answer. No-edit replays and the special source and target gradient forward passes matched ordinary inference exactly at recorded precision.

The 12 cases share four hand-written text pairs and one checkpoint; related wording does not make them independent tasks or establish transfer to unseen models. The comparison uses one random draw per pair/layer, selected head 0, two doses and a short horizon. The source and target objectives can refer to different tokens, and the method does not measure task correctness or the cost of computing and storing directions. [Transfer receipt](../../visuaml-client/voxel-replay/evidence/local-qwen35-gradient-transfer.json)
