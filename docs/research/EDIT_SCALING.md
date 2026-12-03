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
