# Predicting interference between two memory writes

For how a *fixed sequence* of gated writes propagates an existing memory difference, including an exact directional norm identity and pretrained-model replay, see [gated memory stability](DELTA_MEMORY_STABILITY.md).

A memory edit can change what a later edit has left to correct. We derived the difference between applying two updates in opposite orders and tested whether it could predict old answers and help choose an order before reading a new context.

## The two-write law

Let the memory be a matrix S. A query q reads qᵀS. A delta write with address a, desired value x, and strength α adds αa(x − aᵀS)ᵀ. Define rₐ = x − aᵀS and rᵦ = y − bᵀS, both evaluated before either update. For A then B minus B then A, the difference is

```text
α β (aᵀb) (a rᵦᵀ − b rₐᵀ)
```

Orthogonal addresses make the difference zero. Nonzero overlap permits interference, while the residuals determine its size and direction. A change in the matrix only reaches a query if the query can read that change. An old prediction stays ahead when its lead exceeds the difference between the largest and smallest predicted score shifts.

Norm clipping changes the write payload. With pₐ the clipped source residual for A and pᵦ the one for B, A changes B's residual by −(aᵀb)pₐ. Reapply the same clip to get the second payload. Do the symmetric calculation for A after B. The order difference is a times the change in A's payload plus b times the change in B's payload, using the corresponding signs. Orthogonality still suffices with clipping. These calculations fix the addresses, target values, and other readout parameters. The Lean file checks the scalar coordinate identities over integers, while the benchmark checks the complete floating-point calculation against executed writes.

## What changes when each write also forgets

Qwen3.5's gated delta update first multiplies memory by a token-dependent decay. Let `dₐ, dᵦ` be the decay factors for A and B, let `uₐ = aᵀS` and `uᵦ = bᵀS`, and keep the same fixed keys, values and strengths as above. For A then B minus B then A, direct expansion gives

```text
α (dᵦ − 1) a xᵀ + β (1 − dₐ) b yᵀ
+ αβ (aᵀb) [dₐ a (y − dᵦuᵦ)ᵀ − dᵦ b (x − dₐuₐ)ᵀ].
```

When both decays equal one, the expression reduces to the earlier no-decay law. When addresses are orthogonal, the overlap term vanishes but the first two decay terms can remain: the later update can forget part of the earlier write. A simple two-coordinate example with unit writes and decay factors 0.7 and 0.8 gives an order difference `(-0.2, 0.3)`; without decay it is zero. This does not say every orthogonal pair has a nonzero difference, only that orthogonality alone no longer guarantees commutation. [Lean](../../visuaml-client/voxel-replay/proofs/DecayedDeltaOrder.lean) checks the expanded scalar-coordinate polynomial identity over integers; the floating-point replay below tests the matrix expression, not a formal real-arithmetic or full-model proof.

The [Qwen3.5 replay](../../visuaml-client/voxel-replay/tools/bench_qwen35_decayed_write_order.py) captures keys, values and gates from three short prompts in recurrent layers 0, 8 and 16, takes positions 2 and 3 in each of 16 heads, and replays those **fixed activations** from the preceding two-token state. Across 144 head/prompt/layer cases, the median norm of the fixed-write order difference was 0.1156; the maximum coordinate error of the float64 analytical prediction was 7.46e-16. Compared with two runs of the actual float32 recurrent kernel, the maximum coordinate error was 4.92e-7. A Gram–Schmidt counterfactual makes the two captured keys orthogonal while retaining their norms and other captured quantities. Its median decay-aware order-difference norm was 0.0282; direct float64 execution matched the predicted counterfactual to 8.43e-16 per coordinate. Setting both decays to one made the maximum executed orthogonal-control norm 1.48e-15.

These are 144 correlated cases from one checkpoint, three prompts and two adjacent positions, not independent models or behavioral trials. The orthogonal keys are synthetic counterfactuals. The experiment holds each token's captured quantities fixed while swapping the update order; it does **not** reorder input words through the full model, where convolution, keys, values and gates would change. The result describes an internal state difference, not whether a generated answer changes or whether one order is better. [Receipt](../../visuaml-client/voxel-replay/evidence/local-qwen35-decayed-write-order.json)

The reusable NumPy function `decayed_delta_write_commutator` in [delta_order.py](../../visuaml-client/backend/visuaml/fast_weights/delta_order.py) evaluates this fixed-operand prediction. Its tests compare it with direct updates, check that unit decay reduces to the existing no-decay function, and reject nonfinite inputs. It does not infer model operands or establish that swapping real input tokens leaves them fixed.

### A controlled intervention in the full model

To see whether a fixed-write order change can reach model outputs, a separate CPU experiment intervenes inside Qwen3.5's recurrent update. For each of the same three prompts it takes the first four tokens; in one selected head at a time, it swaps the key, value, decay and write strength between positions 2 and 3 while leaving the queries and input text unchanged. Layers 0, 8 and 16 and heads 0 and 1 are specified in advance, yielding 18 cases. This is an artificial intervention, not a natural swap of words: downstream layers and later cache states respond to the modified internal computation.

The original two-token prefix cache supplies the starting state for the analytical prediction. The largest per-coordinate difference between the predicted and observed four-token recurrent-state difference was 8.49e-8. At the end of the four-token prefix, maximum vocabulary-logit differences ranged from 0.00092 to 2.85, and the top-ranked next token changed in one of the 18 interventions. After forcing the same fifth token into both runs, the top-ranked following token agreed in all 18 cases; the vocabulary-logit differences ranged from approximately 0.00090 to 2.06. These are distributional effects of a controlled intervention, not a task-accuracy result or evidence that normal language exhibits the same effect. The 18 cases share one model and only three short prefixes, and no broad population inference is justified. Probability divergences are accumulated in float64 to reduce numerical error. [Intervention experiment](../../visuaml-client/voxel-replay/tools/bench_qwen35_write_order_causal.py) · [Receipt](../../visuaml-client/voxel-replay/evidence/local-qwen35-write-order-causal.json)

### Isolating the targeted memory state

A [follow-up intervention](../../visuaml-client/voxel-replay/tools/bench_qwen35_write_order_rescue.py) repeats those 18 cases and compares four caches before the same forced fifth token: the full swapped-write cache; a **state-only** cache formed by inserting just the altered head's recurrent state into the original cache; a **rescue** cache formed by restoring that head's original state in the swapped-write cache; and a **sham** original-to-original state replacement. Other cache entries are retained from each recipient. The sham exactly reproduced original continuation logits in all cases, and the full intervention matched the preceding experiment's recorded maximum logit gaps exactly.

The memory contribution varied by case. For the largest full continuation effect, layer 0 head 0 on the first prompt, the maximum logit gaps from baseline were 2.0603 for the full intervention, 0.000129 for state-only, and 2.0603 for rescue. In contrast, for layer 16 head 1 on the second prompt, they were 0.5510, 0.5841 and 0.0882. Thus the first case's continuation effect was not removed by restoring that head's final recurrent state; in the second, the state-only transplant produced a substantial effect and restoring the state reduced the maximum gap. The maximum absolute nonadditivity `full − state-only − rescue + baseline` over all logits and cases was 0.00208. These are logit comparisons, not causal percentages: different coordinates can attain each maximum, effects can cancel, and the mixed caches can be off the model's natural trajectory.

For the actual sixth token in each source text, the full intervention increased its log probability in seven cases and decreased it in eleven; these correlated observations neither establish an accuracy benefit nor isolate a natural language task. This test examines one forced continuation after one artificial intervention on one checkpoint. It does not identify exactly which of the remaining altered caches carries the residual effect, prove a naturally used circuit, or establish behavior across independent prompts or models. [Rescue receipt](../../visuaml-client/voxel-replay/evidence/local-qwen35-write-order-rescue.json)

### Tracing downstream cache groups

An exploratory [cache-group trace](../../visuaml-client/voxel-replay/tools/bench_qwen35_write_order_cache_trace.py) follows the two contrasting cases above, selected **after** inspecting their rescue results. For each, it restores components from the original cache into the intervened cache, and separately transplants those components into the original cache. It examines all downstream attention key/value caches, recurrent-state caches, and convolution histories as groups, plus each individual downstream layer. Copying all target-and-downstream components back reproduced baseline logits exactly; copying them in the opposite direction reproduced the full intervention exactly.

In the first case (layer 0, head 0), the full continuation gap was 2.0603. Restoring all downstream caches left a gap of 0.000129, even though the target head's changed state was retained. Restoring attention key/value caches alone left 1.5266, recurrent-state caches alone left 1.5785, and convolution histories alone left 1.7632. Among individual downstream layers, restoring layer 3 gave the smallest maximum gap, 1.6292. These observations indicate that no one of the tested groups or individual layers alone restored the continuation, while the collection of downstream caches did under this intervention.

In the second case (layer 16, head 1), the full gap was 0.5510. Restoring all downstream caches while leaving the target state changed yielded 0.5841, consistent with the earlier state-only result; restoring target and downstream components together gave zero. This supports different conditional roles for the targeted state in these two examples. It does not prove a unique decomposition or that the same components matter on new prompts: cache groups interact, maximum-logit gaps are not additive attribution scores, and mixed caches may be off the model's natural trajectory. Both examples use one checkpoint and one forced continuation, and the selected cases are exploratory. [Cache trace receipt](../../visuaml-client/voxel-replay/evidence/local-qwen35-write-order-cache-trace.json)

### A fixed comparison on fresh prefixes

Before running the [follow-up](../../visuaml-client/voxel-replay/tools/bench_qwen35_write_order_heldout.py), eight new text strings, the two previously selected heads, and the comparison were specified in the script. The prediction was that layer 0 head 0 would have a lower median ratio of **state-only** to full-intervention L2 logit difference than layer 16 head 1. Each case processes only the first four tokens and then forces the fifth. The eight first-five-token sequences are distinct, and none of their four-token prefixes matches the three earlier rescue prefixes. The heads themselves were selected from the earlier exploratory results, so this is a fresh-prefix test of those two heads, not an unbiased sample of layers or heads.

All 16 full effects exceeded the predeclared 0.001 L2 floor. The median state-only/full ratio was 0.000959 for layer 0 head 0 and 0.776 for layer 16 head 1; the layer-0 ratio was lower on all eight paired prefixes. The median remaining/full ratio after restoring the target state was 1.0001 and 0.539 respectively. Sham replacement and restoring all target-and-downstream cache components reproduced the baseline exactly in all cases. The maximum nonadditive L2 remainder divided by the full-effect norm was 0.00375. These ratios compare vector magnitudes, not percentages of explained behavior, and can exceed one. They describe the specified artificial intervention and mixed-cache comparisons, not whether a head is generally a memory circuit or whether any answer is correct. The eight hand-written prefixes are not random or independent model replications; one checkpoint, four-token context, one forced continuation, and two selected heads cannot establish a population law. [Fresh-prefix receipt](../../visuaml-client/voxel-replay/evidence/local-qwen35-write-order-heldout.json)

### Longer prefixes and a limitation on interpreting length

A further [predeclared comparison](../../visuaml-client/voxel-replay/tools/bench_qwen35_write_order_context_lengths.py) tests the same two heads on four new texts at prefix lengths 4, 12 and 24. At each length it swaps the **last two** fixed writes, then forces the next token. All 24 full effects exceeded the same 0.001 L2 floor. Median state-only/full L2 ratios for layer 0 head 0 versus layer 16 head 1 were 0.000121 versus 0.537 at length 4, 0.0361 versus 0.812 at length 12, and 0.0804 versus 0.696 at length 24. The first ratio was lower in all four paired texts at each length. Sham and full-restoration controls reproduced baseline logits exactly in every case; no full intervention changed the top-ranked token after the forced continuation.

The intervened token pair and forced token change when the prefix length changes. Therefore this is a test of the fixed head comparison across several lengths and positions, **not** an isolated causal estimate of context length. Individual ratios vary: for example, the layer-0 state-only/full ratio reached 0.372 in one 24-token case, and the layer-16 ratio fell to 0.0297 in one 12-token case. The four manually written texts, one checkpoint, selected heads and artificial cache mixtures remain narrow evidence; the ratios are not percentages of causation or task accuracy. [Context-length receipt](../../visuaml-client/voxel-replay/evidence/local-qwen35-write-order-context-lengths.json)

### Checking the metric against probability shifts

An uncentered logit norm can count a uniform shift across the vocabulary even though softmax probabilities are unchanged. A [rerun of the same 24 cases](../../visuaml-client/voxel-replay/tools/bench_qwen35_write_order_probability.py) therefore also measures (1) L2 norm after subtracting the mean logit change, and (2) total variation distance between the original and intervened next-token distributions. Both are invariant to a uniform logit shift. Comparisons and softmax are evaluated in float64 from the model's float32 logits. Full-effect eligibility floors were 0.001 for centered L2 and 1e-7 for total variation; all 24 cases qualified.

For layer 0 head 0 versus layer 16 head 1, median **state-only/full** ratios were 0.000119 versus 0.537, 0.0374 versus 0.815, and 0.0706 versus 0.694 for centered L2 at lengths 4, 12 and 24. The corresponding total-variation ratios were 0.000160 versus 0.496, 0.0459 versus 1.090, and 0.0337 versus 0.633. The early-head ratio was lower in all four paired texts at each length under both measures. A ratio above one means the isolated transplant changed that metric more than the full intervention; these ratios are not additive shares or percentages of causation.

The full intervention's total variation from the baseline next-token distribution ranged from 0.000204 to 0.0306, with median 0.00184. The actual following text token's log probability increased in 11 cases and decreased in 13; this small correlated set is not an accuracy benchmark. Sham comparisons were exact, and all original uncentered full-effect norms reproduced exactly. This is a metric robustness check on the same manually written texts and artificial cache mixtures, not new held-out evidence or a general claim about the two heads. [Probability-metric receipt](../../visuaml-client/voxel-replay/evidence/local-qwen35-write-order-probability.json)

### A wider fixed head-and-layer sweep

To test whether the earlier two-head contrast might extend within the same model, a [new sweep](../../visuaml-client/voxel-replay/tools/bench_qwen35_write_order_head_sweep.py) specified three new texts, 12-token prefixes, recurrent layers 0, 4, 8, 12, 16 and 20, and heads 0, 1, 7 and 15 before running. It swaps the last two fixed writes in one head at a time, forces the next token, and measures state-only and state-rescue changes in total variation. The prior hypothesis was that the pooled median state-only/full ratio would be smaller for layers 0–8 than layers 12–20. This is a structured selection of 24 heads in one model, not random sampling of heads or independent model replication.

All 72 cases exceeded the predeclared 1e-7 full-TV floor. The pooled median state-only/full TV ratio was 0.0865 for the 36 early-layer cases and 0.7831 for the 36 later-layer cases. Per-layer medians were 0.0259, 0.1276, 0.0836, 0.5813, 0.8407 and 0.8145 in ascending layer order; the early pooled median was lower separately for each of the three texts and each of the four selected head indices. Individual ratios ranged from 0.000643 to 2.579, so the pattern is not universal and these ratios are not additive causal shares. Full-intervention TV ranged from 4.29e-6 to 0.0297, median 0.000554. Sham copies were exact and no intervention changed the top-ranked token after the forced continuation. The next text token's log probability increased in 39 cases and decreased in 33, which is not an accuracy benchmark.

These cases share one checkpoint, three hand-written texts, a single prefix length and an artificial fixed-write swap. Later layers have less downstream computation, so the comparison does not by itself establish why the pattern occurs. The caches combined in the state-only and rescue arms can be off-trajectory. A broader, independently selected model and task set is necessary before claiming a general depth law or a natural memory circuit. [Head sweep receipt](../../visuaml-client/voxel-replay/evidence/local-qwen35-write-order-head-sweep.json)

### Matching the downstream window size

To investigate the unequal-downstream-depth concern, a [new exploratory comparison](../../visuaml-client/voxel-replay/tools/bench_qwen35_matched_cache_window.py) uses three new texts, the same six layers and two specified head indices (0 and 7). Each artificial intervention is evaluated by transplanting into a clean cache either the targeted head's recurrent state or the cached components of **exactly the next three layers**. It also tests their combination and all downstream caches. The three-layer window controls the number of downstream layers inspected; it does not make their tensor sizes, roles or remaining computation identical.

All 36 cases exceeded the 1e-7 full-effect TV floor and sham copies were exact. For layers 0–8 versus 12–20, the pooled median target-state/full TV ratios were 0.118 and 0.818, while the median three-layer-window/full ratios were 0.296 and 0.378. When comparing just the two measured magnitudes using `target TV / (target TV + window TV)`, the pooled medians were 0.345 and 0.689. This last quantity is a descriptive ratio of two separate interventions, **not** a fraction of causal responsibility; interactions and off-trajectory mixtures prevent that interpretation. The target-state transplant had greater TV than the window transplant in 3 of 18 early cases and 12 of 18 later cases, showing substantial exceptions.

The fixed-window contrast shows that the prior pattern is not explained solely by counting all downstream cache layers in these examples. It does not remove the unequal remaining forward computation or establish a mechanism: each window's content differs, and three short hand-written texts, two selected heads per layer and one checkpoint are not a population sample. Full-intervention TV had median 0.000536 and range 1.54e-5 to 0.0132. [Matched-window receipt](../../visuaml-client/voxel-replay/evidence/local-qwen35-matched-cache-window.json)

For an attention-style slot map there is a complementary theorem. Two fixed replacements of disjoint slots commute. If a fitter recomputes each replacement from the current state, its two writes commute exactly when each proposed replacement would be the same before and after the other write. A physical footprint can be disjoint while the fitting objectives still couple the edits.

## Held-out charts

Nine already trained hybrid checkpoints saw 160 new episodes apiece. Each episode edited two of fourteen records. Both orders were evaluated on two independent query charts, at distortions 0.65 and 1.25. The affine arm used the checkpoint's recurrent write strength. The clipped arm called its trained editor at a fixed cap of 0.65. Each result below requires all fourteen answers to be correct.

The selector read the source chart for B then A once, projected the analytical order difference onto its scores, and chose the order with the stronger weakest target-or-guard margin. It saw neither held-out chart. The oracle chooses separately on each held-out chart and bounds how much any order selector can gain in this experiment.

| Training | Write rule | A then B | B then A | Source selector | Held-out oracle |
| --- | --- | ---: | ---: | ---: | ---: |
| Recall only | Affine | 0/960 | 0/960 | 0/960 | 0/960 |
| Recall only | Clipped | 0/960 | 0/960 | 0/960 | 0/960 |
| Local edit | Affine | 379/960 | 376/960 | 394/960 | 406/960 |
| Local edit | Clipped | 858/960 | 860/960 | 869/960 | 871/960 |
| Cross-context edit | Affine | 448/960 | 444/960 | 460/960 | 470/960 |
| Cross-context edit | Clipped | 875/960 | 877/960 | 883/960 | 883/960 |

For clipped cross-context writes, swapping order changed 16 of 13,440 individual predictions, including one of 11,520 protected predictions. The margin rule certified 11,511 protected predictions as unchanged. Across all six training-and-write-rule combinations, every certified prediction was unchanged. The maximum observed FP32 score-difference error across both write rules was 0.00000620. The largest orthogonal-control state discrepancy in the affine arm was approximately 0.000000149.

The selector recovers some order-sensitive failures. Learning an editor in the first place explains the much larger gap between the edit-supervised and recall-only checkpoints. The comparison uses a fixed dose and synthetic queries. It tests accuracy under order selection and leaves end-to-end planning cost, longer sequences, and language generation open. The certificate protects a prediction against reordering. Correctness of that prediction against an external label remains a separate check.

## Reproduce

From `visuaml-client/voxel-replay`, with the VisuaML backend and the hybrid environment on the Python path:

```powershell
python tools/bench_hybrid_delta_order.py evidence/local-x6-hybrid.pt delta-order.json
python -m unittest discover -s tools -p test_delta_order.py
lean proofs/DeltaWriteCommutator.lean
lean proofs/DisjointRecomputedWrites.lean
```

[Per-checkpoint receipt and indexed motif](../../visuaml-client/voxel-replay/evidence/local-hybrid-delta-order.json)
