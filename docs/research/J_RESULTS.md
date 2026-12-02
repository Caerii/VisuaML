# When early architecture screening pays

See the [local reproduction protocol](J_PROTOCOL.md) and the [I-phase evidence](I_RESULTS.md). The prerelease I6 audit was reproduced from its saved evaluation rows. Across the four confirmation seeds, the fixed whole-table design reached 51.2% on deeper scope tasks, the motif policy reached 48.6%, and the exact expectation of uniform selection from the two eligible designs was 40.7%. The fixed design had already won all three first-cohort seeds.

## J1 and J2 — Equal-cost search and external transfer

| Held-out task | Cap | Static | Successive halving | Motif |
| --- | ---: | ---: | ---: | ---: |
| Deeper scope | 0.700 s | 14.13% | 12.74% | 13.14% |
| Zoology MQAR, 48 tokens | 1.399 s | 99.78% | 13.02% | 26.43% |

On deeper scope, motif minus the fixed default was [-2.69, +0.71] points and motif minus halving was [-1.30, +2.10] points. These are simultaneous 95% intervals.

MQAR motif minus the fixed default was [-89.11, -57.58] points and motif minus halving was [-2.36, +29.18] points. Median updates in the checkpoint selected by static, halving and motif were 96.0, 31.5, 32.5. MQAR all-queries-correct rates were 99.11%, 0.18%, 1.42%, in the same order. At this cap no MQAR motif arm finished its 12-step geometry rung. The policy fell back to its latest completed validation rung, at step 8 in 20 searches and step 4 in four. This directly tests the submitted policy under budget and leaves the incremental value of its geometry on this primary external cell unresolved. The cheaper structure-only policy reached 83.06% in that cell. On scope all 24 motif arms completed the geometry rung and 19 bought continuation for the slot-local variant. The same-shortlist shuffled-score control reached 13.54%, versus 13.14% with the learned scores.

The primary run used 24 paired searches per task and 14 policies. One-time source calibration and fitting took 64.16 seconds. This was prepaid in the primary search window. A first-use deployment that pays for that work exceeds either cap. No measured amortization can reverse a quality deficit at the same deployment cap. The data support estimating amortized preparation cost as 64.16 seconds divided by the number of deployments for this combined two-task archive.

The four source-family × target-family transfer comparisons on longer MQAR sequences all put motif screening ahead of successive halving and behind the fixed architecture. For attention-fitted scores on a GRU target, static, motif and halving scored 95.3%, 64.8% and 25.3%. For GRU-fitted scores on an attention target they scored 100.0%, 87.6% and 71.0%. Each cell used eight paired searches on one target architecture family with a smaller candidate pool. All 32 motif arms on longer MQAR sequences completed their geometry rung, so this comparison also tests the geometry-enabled policy. At the smaller exploratory MQAR cap, static scored 74.6%, motif 10.3% and halving 12.7%. At the larger cap, static and motif both reached 100.0%, and halving reached 99.9%. The six-pair SCAN pilot reached zero exact long-sequence matches in all three arms. It gives no ranking among them.

Separately, the three-seed breadth diagnostics under matched update counts yielded **94.8% versus 94.7%** per-node accuracy on generated CLRS BFS without versus with an explicit legal-edge mask. On the 500 original ListOps test expressions a GRU with uniform pooling reached **37.4%**, versus **44.6%** with learned routing over the input positions. The ListOps stack interpreter reproduced the upstream labels. These are direct architectural comparisons with measured elapsed times and different training contracts from the primary search.

The [search receipt](../../visuaml-client/voxel-replay/evidence/local-j1-j2-search.json) contains every primary policy and seed, the archived checkpoint identities, simultaneous intervals, cap overruns and selected architecture counts.

## J3 — Manipulating early geometry

Six paired seeds. The sign-conjugated sham preserved initial logits and matched the clean endpoint. The rank intervention lowered initial effective rank from **11.39 to 4.05**, while deeper-task accuracy at step 480 moved from **31.63% to 31.09%**. Direct readout misalignment scored **30.38%** and table-slot rewiring scored **30.13%**. Removing auxiliary labels scored **24.68%** and shuffling them produced **20.15%**. Early rank remained a measurable descriptor. This intervention gave little evidence that reducing rank at initialization drives the final generalization result. The rank manipulation also changed the initial function. The supervision result is specific to this matched modular model.

## J4 — Guidance during training and after removal

Six fresh seeds and ten schedules were trained on minibatch streams for 480 updates. The 10% validity criterion on both held-out slices was first reached by three seeds with scaled guidance and two with a learned gate. The no-guidance arm reached it in zero seeds. The 25% and 50% targets remained beyond these runs. The learned gate ended at **9.90%** standard-slice validity and **10.12%** on the shifted slice. Removing the feature reduced those scores to **0.26%** and **0.29%**, below the never-guided learner's terminal **2.08%** and **2.14%**. Fixed and identical handcrafted inputs produced identical results. In this minibatch regime the gate's benefit depended on continuing to supply the feature. The result is evidence about dependence on the supplied computation, with no internalization criterion met.

## J5 — Building graphs from a bounded grammar

The grammar combines routing or residual updates, factorized or dense reference branches, and product or sum merges. The eight structural combinations include a multiplicative branch interface absent from the I6 candidate class. The six-seed diagnostic gave each method four screenings and the same update quota. Handwritten motif conditioning scored **13.27%** on deeper scope tasks, random sampling **12.30%**, evolution **11.69%**, and the parameter-count heuristic **11.69%**. The automatically indexed source motif evidence scored **11.99%** and the shuffled catalogue **11.29%**. Index construction used another **9.59 seconds**. Every policy's output is accompanied by a failing input and its expected answer. The harvested catalogue lost to the handcrafted choices and has no demonstrated discovery advantage. The bounded grammar and update-matched pilot leave larger graph spaces and equal-wall-budget synthesis open.

## J6 — Specialized certificates

Interval, Hessian, cone-support, polynomial and hybrid methods all certified the same **11 of 16** exported cases, visiting the same **47 boxes** with the new stop-on-first-failure traversal. Direct intervals were fastest on these cases. All five original feasible cases again had a positive native full-vocabulary margin under the pinned GPU replay, with a minimum about **0.0279**. A separate exact-rational stress case `v₁ − √(v₁² + 10⁻⁶ + 10⁻⁸v₂²)` gave the polynomial and hybrid methods a certificate within the cap. The interval, Hessian and cone-support implementations did not close that case. The certificate checks strictly cover the exported operator and coefficient box. The native witness checks use the actual model. No uniform native floating-point enclosure has been established.

## J7 — Durable shared-table repair

A trained scope model answered 48 requests sharing a table. Replay applied 48 individual query edits and 12 edits to one shared slot, for **2,880 request-output comparisons** per execution mode. Each cache prediction agreed with native batched execution at the declared tolerance, including exact argmax agreement. Authenticated modes matched rebuilt roots at every committed edit. The shared-table test rejected a valid old database against the latest trusted epoch, rejected a stale topology after migration and survived abrupt exit with an incomplete SQLite transaction. The authority lives outside the cache and assumes a trusted local single writer. The SQLite transaction and manifest update are two operations. The test covers the database crash inside the first operation and detects disagreement against the trusted entry. It leaves crash-safe cross-store authority advancement and multiwriter recovery open.

| Local execution mode | Timed total |
| --- | ---: |
| rebuild | 1.352 s |
| scan | 0.166 s |
| verified | 0.522 s |
| multi | 0.420 s |
| adaptive | 0.596 s |

The unauthenticated native batched rebuild took 0.041 seconds in the 60 measured computations. The SQLite totals include setup, update and close. Compare authenticated modes to authenticated rebuild for the verification cost result. Native forward remains the fastest mode in this local workload.

Maximum absolute native logit difference was 4.77e-06. A deliberately altered shared cached dependency was also rejected when consumed.

The [development and verification receipt](../../visuaml-client/voxel-replay/evidence/local-j3-j7-experiments.json) includes learning trajectories, terminal ablations, source catalogue records, normalization certificates, runtime timings, and the fresh Natural Stories reproduction. The corpus audit reproduced **10,256** identical display words, **110,496** same-position RT matches and **778,521** following-position matches under the pinned package fingerprint. The [maintainer note](NATURAL_STORIES_ALIGNMENT_NOTE.md) retains separate reporting of human reading-time results.
