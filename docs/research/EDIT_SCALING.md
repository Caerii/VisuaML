# How many sequential memory edits survive a new context?

Nine trained hybrid checkpoints receive one, two, four, or eight sequential bounded writes to a 14-record state. Each write has a norm cap of 0.65. The same seeded episodes are reused across write counts. A fresh address chart supplies the test reads at distortion 1.25. Every entry covers 576 episodes across three seeds.

| Training and outcome | One write | Two writes | Four writes | Eight writes |
| --- | ---: | ---: | ---: | ---: |
| Cross-context, all requested and protected answers | 546 | 509 | 408 | 244 |
| Cross-context, all requested answers | 554 | 524 | 428 | 257 |
| Cross-context, all remaining protected answers | 566 | 557 | 549 | 538 |
| Local edit, all requested and protected answers | 538 | 491 | 381 | 200 |
| Recall-only, all requested and protected answers | 0 | 0 | 0 | 0 |

The guard set gets smaller as the number of writes grows, so its counts should not be read as a constant-difficulty trend. Clean recall under the fresh chart was 557/576 for cross-context and local training and 543/576 for recall-only. This is a fixed-dose synthetic workload with no admission gate or reconstruction baseline. It shows where joint success falls, and motivates measuring whether verification and repair can recover the gap at an acceptable total cost.

From the voxel replay directory, run `python tools/bench_edit_scaling.py evidence/local-x6-hybrid.pt scaling.json`. [Receipt and indexed motifs](../../visuaml-client/voxel-replay/evidence/local-edit-scaling.json)

## Verified writes and fallback

A separate run uses 72 fresh streams across the three cross-context checkpoints. Each stream changes eight distinct records, including a deletion marker. An authoritative version store rejects stale writes. After each accepted write, the editor tries up to three doses and verifies all records on the source and one calibration chart. Three separate charts measure the result. The patch-only arm retains its old cache after rejection. The fallback arm rebuilds from the current authoritative values when no patch verifies.

| Policy | Complete held-out reads | Full prefills | Timed work |
| --- | ---: | ---: | ---: |
| Verified patch only | 985/1,728 | 72 | 1.09 s |
| Rebuild on rejection | 1,618/1,728 | 135 | 1.13 s |
| Rebuild every write | 1,716/1,728 | 648 | 1.56 s |
| Exact versioned retrieval | 1,728/1,728 | 0 | 0.48 s |

Fallback reduced prefills but left 98 more complete-read failures than rebuilding. Its timing includes candidate fitting, verification, rebuilding, and reads. Version-store construction and natural-language use of the records are outside these timings. These are synthetic CPU results, not an end-to-end language-model measurement.

Run `python tools/bench_eight_edit_repair.py evidence/local-x6-hybrid.pt repair.json`. [Repair receipt](../../visuaml-client/voxel-replay/evidence/local-eight-edit-repair.json)

Replaying the same streams separates the 110 fallback-policy failures by record. The newest write was wrong on 39 reads, an earlier written record on 60, and an untouched record on 22. Eleven reads failed in multiple groups. On 51 reads, earlier writes were the only failing group. Of the 110 failures, 107 followed an admitted patch and three followed reconstruction. These are diagnostic associations from the same synthetic streams, and motivate checking previously updated records across more varied contexts. [Failure breakdown](../../visuaml-client/voxel-replay/evidence/local-eight-edit-diagnosis.json)

## A second calibration context

On 72 fresh streams, a stricter gate adds an independently drawn calibration chart at distortion 1.25 to the source and original calibration checks. All policies are scored on the same three separate held-out charts after each write.

| Policy | Complete reads | Reads with an older update wrong | Verification field reads | Prefills | Timed work |
| --- | ---: | ---: | ---: | ---: | ---: |
| One calibration chart | 1,585/1,728 | 77 | 33,152 | 130 | 0.86 s |
| Two calibration charts | 1,631/1,728 | 39 | 50,442 | 140 | 0.92 s |
| Rebuild every write | 1,702/1,728 | 6 | 0 | 648 | 1.11 s |

The additional gate reduced errors on earlier updates, at the cost of more checks and ten more rebuilds. Full reconstruction remained more accurate. The extra calibration charts are generated in advance and excluded from timings, while encoding them and checking candidate doses are included. These remain synthetic local timings. [Fresh-stream receipt](../../visuaml-client/voxel-replay/evidence/local-stronger-edit-gate.json)

The three checkpoint seeds individually improved from 541 to 554, 514 to 534, and 530 to 543 complete reads out of 576. This is a replay of the same streams with per-checkpoint reporting, not an independent replication. [Per-checkpoint receipt](../../visuaml-client/voxel-replay/evidence/local-stronger-edit-gate-by-seed.json)

An independently seeded set of 72 streams reproduced the direction of the gain. One calibration chart passed 1,579/1,728 reads, two passed 1,626, and rebuilding passed 1,711. Per checkpoint, one versus two charts scored 532 versus 545, 521 versus 539, and 526 versus 542. The second gate used 50,526 verification field reads versus 33,264 and took 1.40 seconds versus 1.24 in this run. The same checkpoints and synthetic generator were used, so this tests new streams within the same task family. [Independent-stream receipt](../../visuaml-client/voxel-replay/evidence/local-stronger-edit-gate-replication.json)

Breaking the same independent streams down by write position gives one versus two calibration-chart successes of 205/210, 200/202, 189/195, 196/204, 191/199, 195/202, 202/210 and 201/204, each out of 216 reads. The stronger gate improved every position, with gains from two to eight reads. This descriptive breakdown does not establish that choosing when to apply the extra check saves cost. [Per-position receipt](../../visuaml-client/voxel-replay/evidence/local-stronger-edit-gate-steps.json)

On another 72 fresh streams, a fixed selective policy used the second chart only for writes five through eight. It passed 1,632/1,728 complete reads with 42,938 verification field reads. Using one chart throughout passed 1,615 with 33,796 checks. Using two throughout passed 1,643 with 51,240 checks. Timed work was 0.91, 0.85, and 0.95 seconds respectively. Rebuilding every write passed 1,712 in 1.14 seconds. The selective threshold was chosen before these streams, and chart generation remains outside the timing. [Selective-gate receipt](../../visuaml-client/voxel-replay/evidence/local-selective-edit-gate.json)

On a further fresh set of 72 streams, a state-guided policy checked the second chart when the accumulated patch norm before a write was at least 1.0. This fixed threshold was chosen before the run. It requested the extra chart on 243 of 576 writes, passed 1,642/1,728 reads, and used 41,342 verification field reads. The late-write policy requested it 288 times and passed 1,635 with 42,574 checks. Always checking passed 1,648 with 51,324 checks, while one chart passed 1,619 with 33,404. Timings were 1.12 seconds for both selective policies, 1.18 for always checking, and 1.03 for one chart. The state signal resets after a rebuild. This single synthetic comparison does not establish a general optimal threshold. [State-guided receipt](../../visuaml-client/voxel-replay/evidence/local-state-edit-gate.json)

On 72 independently seeded streams, the state-guided policy passed 1,637/1,728 reads with 237 extra checks and 41,286 verification field reads. The late-write schedule passed 1,640 with 288 extra checks and 42,798 field reads. Always checking passed 1,644, while a single chart passed 1,629. Thus the state policy continued to save checks, while its earlier accuracy advantage over the late schedule did not repeat. The same models and synthetic generator were used. [Replication receipt](../../visuaml-client/voxel-replay/evidence/local-state-edit-gate-replication.json)

Another fresh set cycles eight updates over three records, introducing repeated revisions and a deletion. The state policy passed 1,640/1,728 reads with 255 extra checks, versus 1,642 with 288 checks for the late-write policy and 1,664 with 576 checks for the always-two gate. A single chart passed 1,634 and rebuilding passed 1,711. This uses the same synthetic models and generator with a changed update sequence. [Repeated-revision receipt](../../visuaml-client/voxel-replay/evidence/local-state-edit-gate-revisits.json)

The original repeated-revision receipt's `older_fail` field used record position as a proxy for write history. That proxy is invalid when the sequence revisits records. A corrected replay tracks the actual previously written slots, excluding the current slot. It reports 34, 20, 30, 32, and 6 older-record failures for the one-chart, two-chart, late, state-guided, and rebuilding policies respectively. Complete-read counts were unchanged. The distinct-record experiments used ascending slots, where the original proxy matched write history. [Corrected receipt](../../visuaml-client/voxel-replay/evidence/local-state-edit-gate-revisits-corrected.json)

On a new repeated-revision stream with held-out chart distortions multiplied by 1.5, the state-guided policy passed 1,503/1,728 complete reads, compared with 1,480 for one chart, 1,488 for late checking, 1,518 for always checking, and 1,636 for rebuilding. The state policy requested the extra check 281 times, versus 288 for the late policy and 576 for always checking. Calibration distributions remained unchanged. This is a stronger synthetic distribution shift, and the accuracy loss relative to rebuilding grew. [Shifted-context receipt](../../visuaml-client/voxel-replay/evidence/local-state-edit-gate-shift.json)

On a separate shifted set, increasing the second calibration chart's distortion from 1.25 to 1.875 improved full reads from 1,530 to 1,547 out of 1,728. It also increased verification field reads from 48,552 to 50,568 and prefills from 129 to 153. Rebuilding passed 1,641. These are paired policies on the same synthetic streams and do not establish how to select calibration difficulty when the deployment shift is unknown. [Harder-calibration receipt](../../visuaml-client/voxel-replay/evidence/local-hard-edit-gate.json)

On a fresh set with the original held-out distortion range, the harder second chart passed 1,659/1,728 complete reads versus 1,645 for the standard second chart. It used 157 prefills versus 127 and 50,652 verification field reads versus 48,720. Rebuilding passed 1,703. The same synthetic checkpoints and repeated-revision generator were used. [Ordinary-context receipt](../../visuaml-client/voxel-replay/evidence/local-hard-edit-gate-normal.json)

The ordinary-context gain was uneven across checkpoints. Standard versus harder calibration scored 553 versus 559, 548 versus 543, and 544 versus 557 out of 576. Under the stronger shift, the corresponding scores were 505 versus 516, 511 versus 514, and 514 versus 517. These observations include one ordinary-context checkpoint that lost accuracy under the harder gate.

On another shifted stream set, selecting the harder chart only when the pre-write patch norm reached 1.0 passed 1,542/1,728 reads with 224 extra chart checks and 133 prefills. Always using the harder chart passed 1,565 with 576 checks and 158 prefills. The selective standard-difficulty chart passed 1,525 with 254 checks and 116 prefills. The selection changes later states and rebuilds, so the check counts differ across policies. [Selective hard-calibration receipt](../../visuaml-client/voxel-replay/evidence/local-state-hard-edit-gate.json)

On independently seeded streams from the same shifted generator, selective hard calibration passed 1,520/1,728 reads with 247 extra checks and 121 prefills. Selective standard calibration passed 1,516 with 274 checks and 110 prefills. Always-hard passed 1,549, while rebuilding passed 1,666. The extra difficulty provided a smaller gain than in the first run. [Replication receipt](../../visuaml-client/voxel-replay/evidence/local-state-hard-edit-gate-replication.json)

In the first run, selective standard versus selective hard calibration passed 510 versus 516, 510 versus 515, and 505 versus 511 reads across the three checkpoints. In the replication, the comparisons were 484 versus 484, 521 versus 525, and 511 versus 511. Thus the replicated aggregate gain came from one checkpoint.

On fresh repeated-revision streams with the ordinary held-out context range, selective hard calibration passed 1,634/1,728 reads with 238 extra checks. Selective standard calibration passed 1,632 with 253 checks. Always-hard passed 1,661 with 576 checks, and rebuilding passed 1,707. These timings and counts concern the same synthetic models and do not establish that the selective strategy is preferable on other workloads. [Ordinary-context selective receipt](../../visuaml-client/voxel-replay/evidence/local-state-hard-edit-gate-normal.json)

On a further shifted set, scoring each chart separately shows the context range matters. At distortions 0.975, 1.875, and 2.4, one-chart calibration passed 545, 495, and 412 of 576 reads. Standard two-chart calibration passed 556, 504, and 427. Hard calibration passed 559, 503, and 435. Rebuilding passed 569, 534, and 487. These are marginal counts for correlated reads within streams, with a new random seed. [Per-chart receipt](../../visuaml-client/voxel-replay/evidence/local-edit-gate-chart-breakdown.json)

A fresh shifted run compares outcomes on matched read requests. Hard calibration fixed 60 reads that standard two-chart calibration missed and lost 16 that standard calibration passed. Both passed 1,474 and both failed 178. For the state-guided policies, hard calibration gained 25 and lost 12 compared with standard calibration. These counts include correlated reads and reflect the policies' full evolving states, including their different rebuild decisions. [Paired receipt](../../visuaml-client/voxel-replay/evidence/local-edit-gate-paired.json)

On a further 72-stream set, hard versus standard two-chart calibration gained 22 complete reads overall. A 10,000-replicate percentile bootstrap resampling whole streams gave an interval of 5 to 39 additional reads per 72 streams. Selective hard versus selective standard gained 11, with an interval of −3 to 26. This resampling treats streams as independent within this synthetic setup and does not capture uncertainty across model architectures or training procedures. [Stream-level receipt](../../visuaml-client/voxel-replay/evidence/local-edit-gate-clustered.json)

Fresh shifted streams were also tested on the three checkpoints trained for local edits, with no cross-context edit objective. Hard calibration passed 1,513/1,728 reads against 1,493 for standard two-chart calibration. On paired reads, it gained 49 and lost 29. Rebuilding passed 1,620. This repeats the qualitative comparison under a different training objective within the same synthetic architecture. [Local-training receipt](../../visuaml-client/voxel-replay/evidence/local-edit-gate-local-training.json)

The cross-context checkpoints were then run on the same seeded streams. Hard calibration passed 1,535 versus 1,513 for local training, and rebuilding passed 1,638 versus 1,620. For hard calibration the seed-level local versus cross-context counts were 512 versus 511, 516 versus 511, and 485 versus 513. The pooled gain is therefore concentrated in one checkpoint pair. These totals use matched workloads, but the receipt does not retain paired outcomes across training objectives. [Matched cross-context receipt](../../visuaml-client/voxel-replay/evidence/local-edit-gate-matched-cross.json)

On those same streams, recall-only checkpoints admitted no proposed patches under any gate. Every gate therefore rebuilt on all 576 writes and passed 1,305/1,728 complete reads, matching its rebuild control. This shows that stronger verification cannot create an editable representation when the fixed editor cannot find an admissible write. [Matched recall-only receipt](../../visuaml-client/voxel-replay/evidence/local-edit-gate-matched-recall.json)

To investigate the mechanism, a separate 72-stream experiment replaced only the recall model's attention/recurrent mixing parameter with the corresponding edit-trained parameter. Native recall admitted zero patches and rebuilt 648 times, passing 1,713/1,728 held-out reads. The gate swap admitted 427 of 576 writes and reduced prefills to 221, while held-out success fell to 1,145. The fully cross-context-trained model admitted 541 writes and passed 1,656 reads with 107 prefills. This intervention shows that the mixing parameter affects admission, while the remaining trained parameters matter for generalization. The experiment uses ordinary held-out distortions and a new stream seed, so its absolute scores should not be compared directly with the stronger-shift table. [Gate-swap receipt](../../visuaml-client/voxel-replay/evidence/local-recall-gate-swap-stream.json)

On new matched streams, swapping both the mixing parameter and the context-sensitivity parameter into the recall model improved complete recall from 1,160 to 1,466/1,728 compared with swapping the gate alone. It admitted 483 writes versus 430 and used 165 prefills versus 218. Swapping context sensitivity alone admitted no patches, rebuilt on every write, and passed all 1,728 reads. The fully cross-context-trained model passed 1,648 with 546 admitted writes. This is an interaction between two parameter interventions in the synthetic model. It does not isolate how the rest of the trained representation contributes. [Two-parameter receipt](../../visuaml-client/voxel-replay/evidence/local-recall-gate-context-swap.json)

The reverse intervention on another matched set replaced parameters of the cross-context model with recall-trained values. Replacing its gate alone reduced admitted patches from 545 to one, causing 647 prefills and 1,728/1,728 exact reads. Replacing context sensitivity alone admitted 513 patches and fell from 1,628 to 1,341 exact reads. The gate can therefore force reconstruction through the admission policy, while context sensitivity affects the quality of states that are admitted. This is a causal intervention on two scalar parameters in the synthetic model, with reconstruction included in the measured outcome. [Reverse-swap receipt](../../visuaml-client/voxel-replay/evidence/local-recall-gate-reverse-swap.json)

Per-checkpoint replay shows the context-sensitivity swap reduced complete reads from 548 to 457, 537 to 464, and 543 to 420 out of 576. The reverse gate swap admitted zero, one, and zero patches respectively. This is the same stream set separated by checkpoint, not independent replication. [Per-checkpoint swap receipt](../../visuaml-client/voxel-replay/evidence/local-recall-gate-reverse-swap-by-seed.json)

Replaying the same updates and calibration contexts with held-out distortions multiplied by 1.5 preserved the admission counts. The cross-context model passed 1,462/1,728 reads, while replacing its context sensitivity passed 779. The recall model with both edit-trained scalars passed 1,216, versus 656 with the gate swap alone. Reconstruction also depends on the modified context sensitivity, so these results combine patch transfer and rebuilt-state recall. [Shifted swap receipt](../../visuaml-client/voxel-replay/evidence/local-recall-gate-reverse-swap-shift.json)
