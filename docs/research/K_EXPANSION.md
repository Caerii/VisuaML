# K-phase architectural memory and verified reuse

The original J and K-switch receipts remain frozen. This follow-up covers the full K program with a bounded local benchmark. A second stream cohort fixed the checkpoint handling of the development run. It uses disjoint seeds from that run. A repeat of the second cohort exercised stricter library input validation with the same policy, budgets and seeds.

## Using the library

`tools/computational_motifs.py` contains the executable event motifs. The historical `tools/motif_index.py` remains the index of mechanistic evidence. Experiments consume the new interface and leave selection policy, timing and neural training outside it.

```python
import numpy as np
from computational_motifs import BASE, EventBatch, identify, predictions

batch = EventBatch(
    events=np.asarray([[[0, 5, 1], [0, 9, 1]]]),
    query=np.asarray([[0, 0]]),
)
catalogue = {name: BASE[name] for name in ("first", "last")}
decision = identify(predictions(catalogue, batch), np.asarray([9]))
assert decision.motif == "last"
```

An event has an integer key, value and predicate. A query has a key and a zero-based access index. The research fixtures use keys 0–3, values 0–7 and binary predicates. Sum and count are modulo eight. Missing matches return zero. A stack reads from the latest matching entry, and a queue reads from the earliest. The access index can request a deeper matching entry. A filter can select a fixed time window or require a true predicate before reduction. The relation fixture looks one key ahead modulo four. The decision distinguishes an empty portfolio, disagreement among plausible candidates, and poor agreement across the portfolio. These are library decisions over available labels. Independent representative evidence is used in the sequential diagnostic before accepting a match.

## K1 and K2 — A prospective stream

The stream contains 20 tasks per seed with ordinary samples, length shifts, skewed keys, rare matches, rediscovered filtered compositions, mixed policies and a rule outside the catalogue. There are six paired streams at each of two local wall caps. Evaluate a fixed generalist, source-selected architecture reuse, nearest source task, a ridge meta-selector, empty memory, frozen memory, growing memory, successive halving and direct symbolic dispatch. The neural alternatives have matched shape and differ in the structured feature they receive. The architecture can use the raw event representation too. The growing policy attempts to admit a grammar expression using past labeled admission evidence. It does so after committing the current task's decisions and before opening the held-out task. All other diagnostics use the current labeled development panel and leave final labels sealed.

Record setup for the source portfolio, decision and training time, admission work and label counts, held-out verification, and update counts. The task generator and panel materialization are common experimental setup outside the online cap. The measured source preparation applies directly to source-selected, nearest and meta policies. Historical human effort spent designing the base operators, deploying a real label service and deciding the catalogue schema has no measured time. Both costs and quality matter when estimating break-even. The symbolic policy can return the answer directly when the rule fits and gives zero credit for abstention. This makes the symbolic result a coverage-aware comparator. The neural fallback can still earn credit elsewhere.

The separate schedule comparison starts the default immediately for one policy, allows the probe-first policy to choose before training, and measures fixed, search and dispatch on the same four-candidate portfolio. That experiment uses a separate bursty-key generator, two wall caps, and a fixed update allowance debiting discarded candidate training. The update allowance matches optimizer work and reports feature and selection time separately. The retrospective best policy is computed only after scoring.

## K3 — Feature cost, sample efficiency and drift

The J audit counts partial candidate scores as well as completed rungs. Offline profiling separately times initialization, one initial gradient feature, candidate warmup, activation extraction, exact effective rank, a sampled projection sketch, a causal value-swap forward and score arithmetic. A fresh online two-candidate comparison freezes ridge coefficients from source trajectories and tests loss, exact rank and sketch scoring alongside fixed reuse and halving. Every eligible checkpoint is reloaded through the original hash-checking evaluator.

The label diagnostic sweeps 1–128 examples with and without noise. The independent sequential experiment pays for both an active or random choice panel and a representative confirmation panel. Its binomial test spends the prescribed error allowance across all candidates and all looks. It can use up to 256 labels in total. The label-drift test keeps inputs fixed and watches for contradictions with the deployed rule. It also tests a no-change control. These experiments use synthetically available labels. The receipts report synthetic label counts and computation. External acquisition costs remain unmeasured.

## K4 and K5 — Teaching and geometry

The teaching test uses six paired seeds and fresh longer inputs. It compares fixed and learned guidance, dropout, alternation, annealing, intermediate key-match supervision, output distillation and no guidance. At each selected checkpoint record accuracy with and without the feature. A further 30 updates without the feature measure adaptation. Guidance is deliberately strong in this fixture because it supplies the answer as a one-hot channel. The primary internalization endpoint removes that channel.

The causal geometry test preserves a function-equal sign-conjugated sham and compares initial, persistent, midpoint and readout-aligned weight projections. It records activation effective rank, parameter rank, intervention sensitivity and exact behavior at multiple checks. Projection rescales the manipulated matrix and leaves the optimizer configuration fixed. A persistent projection still changes gradient dynamics. Results concern the joint intervention and learning trajectory.

## K6 — Coverage, retrieval and oracle comparisons

Enumerate a small grammar of filtered reductions and admit candidates on two independent source panels. Evaluate base, mined and full grammar content on a different, bursty generator. Alongside diagnostic retrieval, train every eligible candidate to measure each catalogue's retrospective ceiling. The exact symbolic answer and the cost of screening the retrospectively selected candidates are recorded. Automatic recovery of a composition inside a predefined grammar is the tested discovery claim. The benchmark retains a task outside that grammar.

## K7 — Concurrent local authority and repair

Trusted intents and published roots live in a separate SQLite database. Readers verify requested cache leaves against the authoritative root. They retry if the cache is ahead of publication or stale. Two writer threads serialize commits and the authority transaction checks the parent epoch. Worker processes exit abruptly after the durable intent and after cache publication, respectively. Replay reconstructs authoritative inputs and installs the pending root. The test also rejects changed cached data and restored old cache bytes, and rebuilds after removing part of the graph. It assumes trusted input logs, a local host and cooperative writers. Heterogeneous neural operations and shared table updates use the existing trained scope checkpoint. Mode times isolate computation. The concurrent transaction run separately includes authority and persistence. Distributed writers and unrelated production workloads remain outside this fixture.

## Measured results

| Online cap | Growing | Frozen | Successive halving | Symbolic dispatch |
| --- | ---: | ---: | ---: | ---: |
| 0.065 s | 83.66% | 79.97% | 46.03% | 66.51% |
| 0.135 s | 83.44% | 79.61% | 45.33% | 66.51% |

At 0.065 seconds, growing and frozen memory sent 34 and 39 of 120 tasks to search. The paired stream-bootstrap interval for growing minus frozen accuracy was +1.47 to +5.82 points. Measured total time across the same stream was 7.852 versus 7.745 seconds, including admission and evaluation work. Growing memory requested 11520 additional synthetic admission labels.

At 0.135 seconds, growing and frozen memory sent 34 and 39 of 120 tasks to search. The paired stream-bootstrap interval for growing minus frozen accuracy was +1.58 to +5.90 points. Measured total time across the same stream was 16.335 versus 16.211 seconds, including admission and evaluation work. Growing memory requested 11520 additional synthetic admission labels.

Building the source portfolio took 2.883 seconds on this run. The fixture measures the value of reuse under local online caps. Real acquisition costs and a deployment task mix are required for a general amortized break-even claim.

**Schedule at 0.065 seconds.** Fixed 26.74%, search 27.06%, default-first 69.47%, probe-first 74.41%. The retrospective ceiling was 74.72%.

**Schedule at 0.135 seconds.** Fixed 25.56%, search 46.46%, default-first 73.81%, probe-first 73.26%. The retrospective ceiling was 78.80%.

**Schedule at 64 updates.** Fixed 26.26%, search 26.28%, default-first 73.74%, probe-first 73.76%. The retrospective ceiling was 74.24%.

**Geometry cost.** The original J logs contained 37 partial candidate scores and zero completed four-candidate rungs. On a repeat pinned to one logical CPU after the other K runners completed, median warmup took 166.76 ms, activation and loss extraction 12.92 ms, the exact rank calculation 0.635 ms, and its sampled sketch 0.236 ms. On fresh online recall, static reached 99.80%, halving 83.19%, loss 76.46%, exact rank 97.59% and the sketch 95.50%. Every exact or sketch run finished both candidate scores. Fixed reuse had the highest accuracy in this six-seed check.

In the exploratory eight-label sweep with noiseless synthetic labels, disagreement sampling selected the right known rule on 102/102 panels versus 77/102 for random sampling. Neither method reported a match on the 18 unknown or mixed panels at eight labels. These selections used the diagnostic panel itself. The separate experiment below uses independent confirmation and charges both panels.

**Sequential labels at 0% corruption.** active 47/48 at median 128 total labels, random 46/48 at median 128 total labels.

**Sequential labels at 10% corruption.** active 11/48 at median 256 total labels, random 11/48 at median 256 total labels.

The detector raised an alarm for 24/24 first/latest rule reversals, with median 4 labels, and 0/12 unchanged controls. These reversals are deliberately large semantic shifts.

**Catalogue base.** Selected neural model 67.60%, retrospective ceiling 72.40%, symbolic dispatch with abstention 57.01%.
**Catalogue harvested.** Selected neural model 80.95%, retrospective ceiling 83.09%, symbolic dispatch with abstention 66.67%.
**Catalogue oracle content.** Selected neural model 84.66%, retrospective ceiling 85.68%, symbolic dispatch with abstention 83.33%.

**Teaching.** Learned guidance gave 99.91% with the feature and 13.72% when it was removed, against 14.06% for the never-guided control. The longer-input fixture gives little evidence of useful standalone teaching.

**Causal rank.** The unmodified port moved from effective rank 11.38 to 3.36. The persistent projection reached 2.33, with 15.24% exact accuracy versus 14.98% in the control.

**Concurrent repair.** Readers authenticated 109 of 140 attempts. Writers published 12 consecutive updates and advanced to epoch 15 after fault recovery and migration. The two process-exit boundaries, corruption rejection and stale-cache recovery passed. Compute-only multiproof repair ran 3.81 times faster than authenticated rebuild. Native batching remained fastest.

[Evidence and source digests](../../visuaml-client/voxel-replay/evidence/local-k-expansion.json)

## Reproduce locally

Use the existing research Python environment from `visuaml-client/voxel-replay`. Use a fresh directory for each action. `DATA` is the private VisuaML data directory, `K` is a new directory, and `J` is the existing private J run directory.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
python tools/test_computational_motifs.py
python tools/evaluate_k_memory.py K/memory
python tools/evaluate_k_learning.py teaching K/learning
python tools/evaluate_k_learning.py geometry K/learning
python tools/evaluate_k_probe_cost.py J/primary/mqar-results.json K/probe.json
python tools/evaluate_k_proxy_online.py K/online K/probe.json J/primary/frozen.json J/zoology
python tools/evaluate_k_catalogue.py K/catalogue
python tools/evaluate_k_diagnostic.py K/sequential
python tools/evaluate_k_schedule.py K/schedule
python tools/evaluate_k_repair.py K/runtime DATA/scope-checkpoints/scope-scope_supervised-111-480.npz K/repair.json
```
