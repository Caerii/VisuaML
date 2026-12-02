
# Can a frozen model write a new value into temporary memory?

In the [Q-phase experiments](Q_FAST_WEIGHT_LAB.md), VisuaML reconstructed Qwen's recurrent memory updates and designed protected edits with replacement reads from a second execution. This experiment supplies a requested answer and the starting state. The optimizer calculates an edit without borrowing the donor's computation.

A recurrent head stores a matrix. A query reads a weighted combination of its rows. Moving the query backward through later updates gives the address where an earlier edit influences that read. Projecting the address away from protected read directions preserves those reads when the other operations are held fixed. A live model can also change its later keys, queries, and gates, so it matters whether native behavior survives.

## R1–R3 · Synthesis, capacity, and live protection

Qwen3.5-0.8B Base uses the 12 unchanged Q-phase heads. The harness compares a one-step output gradient, one projected step, and an iterative solver with protected recall-margin Jacobians. The optimizer gets the requested answer, the weights stay frozen, and the edit applies to the current sequence.

The iterative solver uses a gradient smoothed across competing tokens, a coefficient-norm ceiling of 0.6, a step radius of 0.2, and up to four iterations. Candidate acceptance uses the exact target logit minus the strongest competing logit. The first eight eligible single-target fixtures form the primary cohort. Eligibility depends on tokenization and intact recipient behavior. The decision rule requires six punctuation-bounded target answers with margins of at least 0.5 logits and all eight original two-token codes. The explicit answer in a prompt is a practical reference. The donor oracle uses a separate path after the donor-free arms. The random control uses the same protected address basis and coefficient norm.

The native run stopped after six eligible cases when GPU work was paused. The iterative edit generated two bounded target answers, Warsaw and Lisbon. Lisbon reached the registered margin with 0.75 logits. Warsaw reached 0.4375. The random control produced zero bounded targets, and the explicit-answer prompt and both donor oracles passed the margin in all six cases. Every iterative edit preserved the original two-token recall. The held paraphrase was correct in five of six cases for both clean and edited models. Both longer distractor prompts preserved all six codes. The primary cohort remains incomplete. Even if both remaining cases pass, the final count can reach at most three against the six-case decision rule.

Across the six cases the largest discrepancy between fixed-trajectory and live read change was about 0.106 at a target read and under 0.001 at a protected read. The receipt records the exact values and each control. The dominant result is higher intended answer scores and two bounded answers with intact measured recall, alongside a clear shortfall on the registered reliability target.

The capacity sweep tests 1,920 single-head and 1,728 multi-head conditions in reference arithmetic. With four associations, six protected queries per head, high address overlap, and rank two per head, two or four heads made the equations feasible. The median minimum norm was 49.2 with two heads and 18.6 with four. At a norm budget of four, none of 24 draws reached the target exactly at any head count. The equations can have a solution too large to use. Direct evaluation and the stacked linear design agreed within 1.9e-15 across the sweep.

## R4 · Timing causal influence between reads

The CPU-compiled harness fixes a source state, two candidate downstream reads, and one same-layer sham. It tests single and paired restorations at the last two suffix tokens, an earlier restoration followed by a later rescue, and sufficiency by moving edited late reads into the clean context. The probe families include capital retrieval and notebook-code recall. Native execution is deferred during the GPU pause.

## R5 · Forecasting retention from a prefix

A sequence of gated writes can preserve some directions while erasing others. Multiplying the realized transition operators gives the conditional transformation of an earlier perturbation. A forecast can only use past operators and past probe directions. On 15 recorded Qwen traces and 265 matched trace, cut, and horizon combinations, the mean past operator had a pooled absolute error of 0.0853. The mean scalar gate had 0.1747, the recent scalar gate 0.1972, recent key overlap 0.1312, and repeating the last operator 0.1148. The mean operator beat the mean scalar gate on 182 combinations, lost on 82, and tied on one. These are overlapping observations from 15 traces.

The precision replay pins the captured keys, queries, values, and gates, then casts the recurrent state after each step. Median relative read reconstruction error was 0.00217 without rounding, 2.34e-07 with bfloat16 casts, 0.00217 with float16 casts, 0.0961 with symmetric 8-bit casts, and 0.389 with symmetric 4-bit casts. These errors describe cache arithmetic on replayed inputs. A deployed lower-precision cache can also change subsequent model computations.

## R6 · Matched 9B protected edits

The Prism harness is ready for matched Qwen3.5-9B Q4 and Bonsai 2 9B PTQ runs with identical native tokenizer data. It applies whole-matrix, ordinary and protected low-rank donor controls to the same head index and frozen layer scope. Four CPU checks cover offsets, random-control dose, native operand parsing, and a mock of the serialized-state intervention route. The new 9B behavioral comparison is deferred during the GPU pause.

## R7 · Versioned recurrent snapshots

The snapshot harness writes a versioned, checkpoint-bound recurrent artifact, reloads it into a fresh compatible context, and compares selected matrices, all matrices, and matrices plus convolution state. Text retrieval, stale snapshots, and reset are controls. It checks recall immediately and after an unrelated sentence. The harness is staged for later native execution. Persistent learning remains an open question.

## R8 · Comparing trained memory architectures

Three seeds share the same training examples at 120 steps. A second comparison uses the saved state within 0.5 seconds of optimizer work and checkpoint copying. Shared example generation, warm-up, and independent scoring fall outside that meter. The held-out 48-event sequences are four to six times as long as the training sequences.

| Memory operator | Equal exposure, /1,536 | Training seconds | Within 0.5 s, /1,536 |
| --- | ---: | ---: | ---: |
| Attention | 825 | 0.442 | 833 |
| Additive | 946 | 0.757 | 925 |
| Delta | 1,340 | 1.235 | 1,289 |
| Gated delta | 1,221 | 1.473 | 1,116 |
| Gated delta with address separation | 1,224 | 1.790 | 1,066 |
| Attention plus gated delta | 992 | 1.904 | 875 |

Penalizing overlap between learned addresses reduced RMS overlap from 0.197 to 0.195 and reduced the median norm for a unit edit with eight protected addresses from 1.277 to 1.270, averaged across the three seeds. Accuracy changed by three answers at equal exposure. The variant scored lower after equal metered training time. This small result isolates a geometry intervention and leaves stronger effects and larger workloads open.

## R9 · Can stored motifs repay their acquisition cost?

Each task exposes a family signal identifying two possible rules. The benchmark hides the actual rule from the learner and changes the mixture halfway through the stream. A separate workload raises the price of diagnostic labels.

Active symbolic search chooses an input on which the candidates disagree. It achieved 100% with one purchased label per task in both workloads. At 48 tasks per stream, the simulated evidence cost averaged 0.024 for turnover and 0.084 with the price shift. Growing memory achieved 98.60% and 98.81% at evidence costs of 0.157 and 0.638. Same-portfolio halving reached 100% with evidence costs of 0.064 and 0.209. Growing memory bought 40 confirmations before the price increase and none after it. A well-chosen observation is cheaper than maintaining a history in this portfolio. Larger and noisier candidate families remain a separate test.

## Reproduce locally

Run from `visuaml-client/voxel-replay`. The native commands use the local checkpoints and runtime from the Q-phase report. Run those commands after the GPU pause ends.

```powershell
python -m unittest discover -s tools -p 'test_fast_weight*.py'
python -m unittest discover -s tools -p 'test_prism*memory*.py'
python tools/fast_weight_protected_capacity.py C:/runs/r-protected-capacity.json
python tools/fast_weight_retention_spectra.py C:/runs/q-fast-weight.npz C:/runs/r-retention-spectra.json
python tools/compare_fast_weight_architectures.py C:/runs/r-architecture.json
python tools/bench_memory_operator_dispatch.py C:/runs/r-operator-dispatch.json
python tools/qwen_donor_free_memory.py C:/checkpoints/qwen35-08b C:/runs/r-donor-free.json
python tools/resume_qwen_synthesis.py C:/checkpoints/qwen35-08b C:/runs/r-donor-free.json
python tools/summarize_fast_weight_synthesis.py C:/runs/r-donor-free.json --capacity C:/runs/r-protected-capacity.json --retention C:/runs/r-retention-spectra.json
python tools/qwen_temporal_mediation.py C:/checkpoints/qwen35-08b C:/runs/r-temporal-mediation.json
python tools/qwen_versioned_recall.py C:/checkpoints/qwen35-08b C:/runs/r-versioned-recall.json
python tools/prism_protected_memory.py C:/runs/prism_bridge.dll C:/prism-runtime C:/checkpoints/model.gguf C:/runs/r-prism-protected.json
```

The [R-phase receipt](../../visuaml-client/voxel-replay/evidence/local-r-fast-weight-synthesis.json) contains the independent aggregation, the CPU training comparison, and the operator dispatch summary. Full raw receipts and the pilot traces are retained in the local research data directory.
