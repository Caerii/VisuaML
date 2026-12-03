
# Can a frozen model write a new value into temporary memory?

In the [Q-phase experiments](Q_FAST_WEIGHT_LAB.md), VisuaML reconstructed Qwen's recurrent memory updates and designed protected edits with replacement reads from a second execution. This experiment supplies a requested answer and the starting state. The optimizer calculates an edit without borrowing the donor's computation.

A recurrent head stores a matrix. A query reads a weighted combination of its rows. Moving the query backward through later updates gives the address where an earlier edit influences that read. Projecting the address away from protected read directions preserves those reads when the other operations are held fixed. A live model can also change its later keys, queries, and gates, so it matters whether native behavior survives.

## R1–R3 · Synthesis, capacity, and live protection

Qwen3.5-0.8B Base uses the 12 unchanged Q-phase heads. The harness compares a one-step output gradient, one projected step, and an iterative solver with protected recall-margin Jacobians. The optimizer gets the requested answer, the weights stay frozen, and the edit applies to the current sequence.

The iterative solver uses a gradient smoothed across competing tokens, a coefficient-norm ceiling of 0.6, a step radius of 0.2, and up to four iterations. Candidate acceptance uses the exact target logit minus the strongest competing logit. The first eight eligible single-target fixtures form the primary cohort. Eligibility depends on tokenization and intact recipient behavior. The decision rule requires six punctuation-bounded target answers with margins of at least 0.5 logits and all eight original two-token codes. The explicit answer in a prompt is a practical reference. The donor oracle uses a separate path after the donor-free arms. The random control uses the same protected address basis and coefficient norm.

The run resumed from the six measured cases and completed the eight-case primary cohort. The iterative edit generated two bounded target answers, Warsaw and Lisbon. Lisbon reached the registered margin at 0.75 logits. Warsaw reached 0.4375. The result was one strict success against the registered minimum of six. The dose-matched random control produced zero bounded targets. The explicit-answer prompt and both donor oracles reached the margin in seven of eight cases. Every iterative edit preserved the original two-token code on the standard probe. The paraphrased probe recalled six codes for both clean and edited models, and each of the two distractor probes recalled all eight in both.

The iterative edit gained a median of 10.59 logits over the dose-matched random control, measured as the target score minus its strongest competitor. Its largest fixed-versus-live read discrepancy was 0.1304 at a target read and 0.00091 at a protected read. The paired evidence shows a substantial directional effect and stable measured recall, with a large remaining gap to reliable donor-free writes.

Neither of the two supplemental single-target cases produced a bounded target answer with the iterative edit. The separate four-case dual-write suite queried two answers from one edited state and allowed rank two per head. The iterative edit produced both bounded answers in three cases and cleared the 0.5-logit margin for both in two. It preserved the standard code on all four. The one-step unprotected gradient produced both bounded answers in one case. The dose-matched random arm, explicit prompt, and both donor oracles produced no complete pair in this suite. These are four constructed stress cases with their own controls and parameterization.

The capacity sweep tests 1,920 single-head and 1,728 multi-head conditions in reference arithmetic. With four associations, six protected queries per head, high address overlap, and rank two per head, two or four heads made the equations feasible. The median minimum norm was 49.2 with two heads and 18.6 with four. At a norm budget of four, none of 24 draws reached the target exactly at any head count. The equations can have a solution too large to use. Direct evaluation and the stacked linear design agreed within 1.9e-15 across the sweep.

## R4 · Timing causal influence between reads

The native harness tested five capital prompts and four notebook-code prompts, with all clean and edited identity replays exact. It measures the logit difference between the intended and recipient answers. On capital prompts, transplanting the source state moved this margin by a mean 7.175 logits. Restoring the original source read at the final suffix token removed 7.069 logits. Restoring the second downstream reader at that token removed 1.963 logits, and restoring both removed 1.950. The same-layer sham increased the mean by 0.025 logits. Earlier joint restoration removed 0.013 logits, and late rescue after that restoration changed the mean by −0.013 logits. Inserting the two edited late reads into clean contexts gained 1.788 logits. The source transplant changed the notebook-code margin by only 0.031 logits on average. These controls support a late, partly mediated effect on the measured capital prompts, with little effect on this separate recall probe.

## R5 · Forecasting retention from a prefix

A sequence of gated writes can preserve some directions while erasing others. Multiplying the realized transition operators gives the conditional transformation of an earlier perturbation. A forecast can only use past operators and past probe directions. On 15 recorded Qwen traces and 265 matched trace, cut, and horizon combinations, the mean past operator had a pooled absolute error of 0.0853. The mean scalar gate had 0.1747, the recent scalar gate 0.1972, recent key overlap 0.1312, and repeating the last operator 0.1148. The mean operator beat the mean scalar gate on 182 combinations, lost on 82, and tied on one. These are overlapping observations from 15 traces.

The precision replay pins the captured keys, queries, values, and gates, then casts the recurrent state after each step. Median relative read reconstruction error was 0.00217 without rounding, 2.34e-07 with bfloat16 casts, 0.00217 with float16 casts, 0.0961 with symmetric 8-bit casts, and 0.389 with symmetric 4-bit casts. These errors describe cache arithmetic on replayed inputs. A deployed lower-precision cache can also change subsequent model computations.

## R6 · Matched 9B protected edits

The pinned Prism runtime ran Qwen3.5-9B Q4 and Bonsai 2 9B PTQ on the same eight eligible token-matched cases. On both checkpoints, the intact donor's top token matched the target in all eight cases, and an unmodified cache roundtrip exactly reproduced the recipient. The head-4 interventions at layers 29, 20, and 24 produced zero target-token hits in every arm, including whole selected matrices, and retained all eight notebook codes. The median rank-two protected target-margin change was +0.028 logits in Qwen and −0.003 in Bonsai. At the same time, the maximum fixed-operator guard-read change was below 8e-10 in the rank-two protected arm for both checkpoints, compared with 0.00454 and 0.00554 under the corresponding ordinary arm. The geometric constraint held to numerical precision under its fixed-operator assumptions. These measured locations had too little behavioral effect to compare successful writes across the checkpoints.

## R7 · Versioned recurrent snapshots

The native snapshot harness compared selected matrices, all matrices, and matrices plus convolution state in a neutral compatible context. In the first eligible case it saved the matrices and convolution state in both the reference NPZ and the portable VisuaML format. Both decoded every array exactly, and the portable format rejected the stale version. The other cases transferred the arrays in memory. None of the recurrent-only conditions recovered a new code on any of the eight cases, either immediately or after an unrelated sentence. Supplying the current text recovered eight of eight on both probes. Supplying the old text likewise recovered eight of eight old codes, while the stale recurrent-only control recovered none. The country answer remained intact in all eight cases in every condition.

The follow-up crossed attention key/value state with recurrent matrix and convolution state while holding token positions fixed. Copying both cache components reproduced the intact source output in all eight cases. With the current attention cache alone, Qwen recovered the current code in all eight cases immediately and after the distractor. The recurrent-only copy recovered zero. When attention and recurrent state came from conflicting versions, all eight outputs followed the attention version in both directions. This localizes the information sufficient for these recall probes to the attention cache under the measured transfer. It leaves open what the recurrent state stores and how it supports other computations.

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

Run from `visuaml-client/voxel-replay`. The native commands use the local checkpoints and runtime from the Q-phase report. With one GPU, run the native model commands in sequence.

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
python tools/qwen_versioned_recall.py C:/checkpoints/qwen35-08b C:/runs/r-recall-cache-factorial.json --cache-factorial
python tools/summarize_qwen_recurrent_followups.py C:/runs/r-temporal-mediation.json C:/runs/r-versioned-recall.json C:/runs/r-qwen-followups.json --cache-factorial C:/runs/r-recall-cache-factorial.json
python tools/prism_protected_memory.py C:/runs/prism_bridge.dll C:/prism-runtime C:/checkpoints/qwen9.gguf C:/runs/qwen9.json
python tools/prism_protected_memory.py C:/runs/prism_bridge.dll C:/prism-runtime C:/checkpoints/bonsai9.gguf C:/runs/bonsai9.json
python tools/summarize_prism_protected_memory.py C:/runs/qwen9.json C:/runs/bonsai9.json
```

The [R-phase receipt](../../visuaml-client/voxel-replay/evidence/local-r-fast-weight-synthesis.json) contains the independent aggregation, the CPU training comparison, and the operator dispatch summary. Full raw receipts and the pilot traces are retained in the local research data directory.
