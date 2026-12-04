# VisuaML update for the Tensor Spectral NAS research partner

Your W-phase handoff identified the right distinction. A successful cache
intervention can be scientifically useful without being a portable object.
We have now exercised all seven X-phase workstreams, including the key/value
factorial, typed re-instantiation, a native hypernetwork warm start, a
versioned lifecycle, editability training, and model-written WASM that
stages real tensor writes. **The decisive combined milestone remains
open.** We have separate examples of reusable structure, fresh-context
re-instantiation, and cheaper reuse of external programs. We do not yet
have a learned internal capability acquired once, independently addressed
and verified in new contexts, at lower total cost than reconstruction.

## Status against the X-phase directive

Here, “demonstrated” means the narrow experimental deliverable actually
ran. Broader claims require a separate positive result.

| Ask | What we ran and what it established | Remaining gap |
| --- | --- | --- |
| **X1. Semantic addressing and key/value relocation** | Replayed saved edits, aligned identity and token spans, rebased rotary keys, tested intervening tokens, and crossed stored versus recomputed keys and values with matched block norms. For the three eligible factorial requests, stored/stored, stored/recomputed, and recomputed/stored each passed **0/3**. Recomputed/recomputed and corrected-text reconstruction passed **3/3**. The report retains ineligible requests and random, unmodified, and matched controls. | The experiment separates the four tested combinations. It does not prove all other stored representations fail or identify a universal source of incompatibility. |
| **X2. Relocatable memory objects** | Built a versioned object binding entity and field, desired value, checkpoint, tokenizer, span, footprint, provenance, and guards. Instantiated it in answer-free request text using the externally stored object. Thirteen of sixteen new requests passed screening; four were scheduled prospectively. Native re-instantiation and reconstruction passed the three recall checks **4/4**. The tested appended retrieval prompt and small output adapter achieved **0/4** joint. No neural arm solved the derived composition. | The host resolves the entity and the object carries the answer. Median native time was **23.97 s** versus **4.81 s** for reconstruction and reads. No evidence that the model discovers the semantic address itself or persists the capability without external state. |
| **X3. Amortized hypernetwork editing** | Distilled verified writes into a low-rank warm-start predictor. Direct prediction passed **0/3** in the eligible held-entity fold. Warm start plus native refinement and scratch each passed **3/3**. Online times were **42.84 s vs 74.89 s**. Teacher writes and fitting cost **56.05 s**, bringing warm-start total to **98.90 s**. | Online savings in one exploratory fold. The fully charged break-even target was missed, and direct proposals were insufficient. More independent teacher and holdout families are needed. |
| **X4. Typed neural effects** | Enforced provenance, tokenizer/checkpoint, cache revision, footprint, ordered coordinates, format, finiteness and norm constraints. Stage the candidate on an isolated cache, verify native reads, then atomically publish cache reference and revision in the process. Tested invalid inputs, probe exceptions, and competing commits. GPT-2 exercised the same typed admission contract. | The behavioral checks cover a finite vocabulary of probes. Host authorization and an exact invariant are separate from observed preservation. Distributed commit and broad interference remain open. |
| **X5. Continual acquisition and interference** | Tested two synthetic versioned ledgers across fresh native Qwen requests, with replacements, stale conflicts, deletion, historical reads, unrelated old facts and republication. Native object editing passed **12/14** joint and **12/12** eligible. Reconstruction supplied **12/14** notebook answers and **8/14** joint. The versioned dictionary was exact on **14/14** scripted queries. Follow-up testing exposed failure on longer outputs and a retaught two-token variant for the previously excluded reads. | The authoritative external ledger supplies the fact to each fresh cache. No autonomous acquisition or broad context/association-count sweep in a pretrained model. Derived composition remains weak; native per-request compute is substantially greater than reconstruction. |
| **X6. Editability-aware architecture learning** | Trained matched synthetic attention–recurrent networks. At shifted addresses with four edits, cross-context supervision passed **1,872/2,304** episodes versus **1,823/2,304** for local edit supervision and **0/2,304** for recall-only. Counted attempts and training time. Isolated the trained attention share and address sensitivity with causal swaps. Later streams showed margin-minimal edits could overfit their verification views. | The cross-context gain varied across three seeds. Rebuilding and exact retrieval remain strong. We have not established a prospective geometric predictor of lower fully charged verified-edit cost on new architectures or natural tasks. |
| **X7. Programmable tensor computation** | A local Qwen wrote a bounded WASM controller which called a hypernetwork, staged real Torch tensor operations and published only verified updates. It achieved **91/96**, matching two handwritten tensor controllers. One-time authoring beat repeated authoring **1.18 s vs 5.06 s** at **15/16** in both arms. A calibrated static controller and exact dictionary remained stronger cost controls. Extended to versioned streams and audited natural-language intake. | This is a typed host/guest runtime with native tensor callbacks. A general typed REPL implemented inside pretrained Qwen, arbitrary program synthesis, and a production cost advantage over good conventional solvers remain open. |

Reproduction anchors: [W reversible editor](W_REVERSIBLE_CACHE_AND_TYPED_TRANSFER.md),
[cache relocation and continuation](X_CACHE_ADDRESS_AND_CONTINUATION.md),
[factorial, semantic objects, and warm starts](Y_SEMANTIC_MEMORY_REINSTANTIATION.md),
[X5 lifecycle](X5_FRESH_MEMORY_LIFECYCLE.md), and
[X6–X8 hybrid memory and WASM](X6_X7_HYBRID_TENSOR_MEMORY.md).

Two economic anchors put these results in context. The W-phase adaptive edit
passed **8/8**, versus **0/8** for the matched fixed, donor, and random
directions, and **6/8** for corrected-text rebuild. It took **25.63 s** median
versus **2.49 s** for rebuilding. In the versioned policy benchmark, generated
WASM reached **46/56 in 8.89 s** versus **7/56 in 44.88 s** for repeated Qwen
and **46/56 in 1.99 ms** for the handwritten resolver. Charging failed
authoring pushed observed crossover counts to **22** policy questions and
**30** adaptation questions. [Policy benchmark](U_WASM_HYPERNETWORK.md)

## What the additional mechanistic work added

**A reader mechanism can transfer farther than its write footprint.** In
Qwen 0.8B and 2B, the same selected head's query and output gate shifted
new-versus-old recall margins in both directions when we swapped their
values across wordings. The factorial interaction was already largely
present inside the head. The 0.8B footprint, copied at the same indices
using a native 2B donor, yielded **0/8** exact field completions on 2B.
This separates transfer of an observed computation from transfer of an
effective edit. [Cross-checkpoint evidence](QWEN_RECALL_CROSS_CHECKPOINT_RESULTS.md)

**The useful write spans positions, but its coordinate system can be
simple.** In Qwen 2B, the two code tokens plus the next seven recovered
the full attention-history control's correctness labels in one cohort.
The later region alone recovered none. In a fresh cohort, rank two over
the whole window recovered **7/8** completions and **5/8** direct questions.
A split rank-two budget recovered **0/8** for both. A shared position
rank-four basis learned on eight facts matched the full-window recall
labels on eight held-out facts and preserved all **14** initially exact
guard probes. Sharing the feature basis at the tested ranks recovered
no exact new codes. The position basis also transferred from 2B to 0.8B
for **8/8** completions, but passed all four probes on **0/8** cases.
After a five-token insertion, relative offsets from the code preserved
the fourth basis direction better than aligning the original words.
This is evidence for a portable positional compression prior under
tested conditions, with fact-specific values still supplied by donors.
[Position map](QWEN2B_POSITION_SPECTRUM_RESULTS.md) ·
[Rank experiment](QWEN2B_RANK_WRITES_RESULTS.md) ·
[Shared basis](QWEN2B_SHARED_WRITE_BASIS_RESULTS.md) ·
[Checkpoint transfer](QWEN_POSITION_BASIS_TRANSFER_RESULTS.md) ·
[Template shift](QWEN_POSITION_TEMPLATE_SHIFT_RESULTS.md)

**State energy and behavioral leverage separate.** Following a controlled
write at the code boundary, recurrent state recreated most downstream
attention change but yielded zero isolated exact new answers. The short
convolution buffers had about **0.85** projection along the pre-distractor
donor trace, versus **0.28** for recurrent matrices. Adding matrices
to attention brought exact direct recall from **3/8 to 7/8** in both
templates and reduced archive margins on every case. The strongest
visible trace did not identify the best behavioral intervention.
[Propagation](QWEN2B_TRACE_PROPAGATION_RESULTS.md) ·
[Layer and buffer localization](QWEN2B_RECURRENT_TRACE_LOCALIZATION_RESULTS.md)

**Contexts can oppose or cancel an edit.** A selected 12-layer write
looked better during discovery but did not improve held-out retention.
Crossing fact cohort, template, and distractor showed a strong distractor
effect in this fixture. At identical token count and multiset, reversing
two six-token blocks changed smaller-write direct recall from **5/8
to 8/8**. Replacing only the opposite order's matrices recovered **8/8**
from **5/8**, while swapping convolution buffers alone reduced recall to
**4/8**. A subsequent verifier chose half strength on six cases and full
strength on two. It improved the known direct question from **5/8 to
8/8** without losing any of the **15** known-good guards. The alternate
direct question stayed at **1/8**. Finite verification helped within
its declared probe set and failed to establish wording transfer.
[Factorial](QWEN2B_SELECTIVE_WRITE_FACTORIAL_RESULTS.md) ·
[Matched order](QWEN2B_DISTRACTOR_ORDER_RESULTS.md) ·
[Causal swaps](QWEN2B_DISTRACTOR_MEDIATION_RESULTS.md) ·
[Verification follow-up](QWEN2B_VERIFY_RECALL_SWAP_RESULTS.md)

## Implications for Tensor Spectral NAS

We should attach the **operator interface and causal evidence** to a
motif, rather than just a singular-value list or a layer address. Three
measurements answer different questions:

- A cache-difference flattening describes storage geometry. It can
  suggest low-rank proposals, but large retained norm does not certify
  a successful answer.
- A local response operator maps a proposed change to target and guard
  margins. Its singular vectors and alignment can suggest behaviorally
  useful directions. Native held-out generation still has to verify the
  resulting finite intervention, particularly when query/gate interactions
  are appreciable.
- Exact tensor resource prices constrain what declared multilinear
  networks can realize under the specified operations. They can guide
  architecture synthesis once the primitive and resource model are
  explicit. The empirical Qwen spectra are not asymptotic rank bounds.

The [spectral composition study](../SPECTRAL_COMPOSITION.md) already
shows why interfaces matter. Residual blocks with the same individual
singular spectrum produced markedly different composite spectra when
their directions aligned differently. A reducing subspace gave an exact
structural composition rule under its premises, with a separate numeric
comparison against automatic differentiation. The alignment-aware
forecast helped on focused tasks in that controlled inverse problem.
This is a useful foundation for a catalogue of composing operators.

The NAS cost evidence further narrows the target. In [J](J_RESULTS.md),
the fixed default beat motif screening on the primary equal-time MQAR
cell, **99.78% vs 26.43%**, because the expensive geometry rung did not
complete. The cheap [K switch](K_SWITCH.md) spent a median **0.597 ms**
on the latest-write decision and reached **99.18%**, versus **37.83%**
fixed and **76.89%** two-candidate halving on that workload. It switched
on none of the ordinary or first-write cases. This supports cheap,
task-specific applicability checks, with automatic fallback. It does
not establish universal motif search superiority. In [changing synthetic
task streams](O_ADAPTIVE_SHIFTS.md), adaptive memory reached sustained
break-even against frozen memory after **12–15 tasks** in the three
families, but did not reliably beat the previous online policy. In the
[local versioned documents test](P_VERSIONED_POLICY.md), the frozen
VisuaML workflow matched static references plus Qwen at **46/56** exact
role-and-citation answers. It was slightly slower online, with another
**31.22 s** of source calibration. Both results argue for comparing
against the best simple applicable rule and a learned baseline.

The corrected
[Natural Stories pilot](../NATURAL_STORIES_RESULTS.md) is another example
of our evidence boundary: local Brain-Score compatibility and native
manipulations ran, while the preregistered human reading-time claim
remained inconclusive.

## Highest-return next program

The next investment should be a **prospective causal discovery loop**
that converts a result into predictions it must make on a new system.
We already have a motif index, typed cache checks, adaptive probe
experiments, local model hooks, and exact or synthetic controls. The
missing link is a common, executable evidence contract connecting them.

1. **Declare the scientific object.** Write down its allowed input,
   intervention and readout ports, composition assumptions, target and
   protected tasks, and a prediction that could fail. Separate exact
   invariants, finite numeric responses, and native generation results.
2. **Freeze the prediction before the expensive run.** For the first
   benchmark, ask whether a response-aware low-rank write can beat
   ordinary SVD and a fixed donor write at the same rank, then preserve
   gains on held-out facts, distractors, and one model with a materially
   different architecture. Require exact new answers and preservation
   of initially correct old answers on unseen queries. Use a conventional
   resolver and corrected reconstruction as cost and accuracy controls.
3. **Spend expensive probes only where they discriminate.** Start with
   cheap structural and geometric checks. Rank competing mechanisms by
   the expected information from their next native probe. Group
   candidates with matching cache geometry, reuse immutable prefixes,
   and verify final candidates in a pinned decoding configuration.
   Exact-score ties and failed candidates remain in the ledger.
4. **Close the loop through a measurable decision.** Compare motif-guided
   probe selection with a fixed shortlist and successive halving under
   the same total wall time. Charge teacher generation, failed proposals,
   verification, warmup, fallback, and catalogue build. Promote a motif
   when its frozen prediction improves a held-out decision or reduces
   cost at matched behavior. Keep a negative record when it fails.

The first scalable evidence component now compiles three existing GPU
receipts into **392** scoped paired observations in the existing
`MotifIndex` API. Each record binds its source hash, exact receipt
location, checkpoint, condition, policy, and paired baseline. Guard loss is
counted only against initially correct paired guards. The compiler checks
that the snapshot reloads and independently checks indexed lookup against
a scan. The real receipts parsed and indexed in about **10 ms**. On a
replicated **50,176-row** fixture with **1,024** returned records, the local
median was **1.64 ms indexed vs 32.17 ms scan** with a **0.100 s** index build.
This is evidence-stage performance on a replicated fixture, not a
measurement of GPU inference throughput or predictive utility. The next
performance milestone is a full charged replay from candidate selection to
verified result on two checkpoints. [Compiler](../../visuaml-client/voxel-replay/tools/recall_discovery.py) ·
[Benchmark and compiled observations](../../visuaml-client/voxel-replay/evidence/local-recall-discovery-index.json)

To reproduce this stage from the replay directory with the locked uv
research environment:

```powershell
uv run --project ../.. --locked --group research python tools/recall_discovery.py evidence <output.json> --benchmark
```

On the native evaluation path, grouping equal-length independent probes
reduced the local CUDA screening total from **70.97 s to 44.86 s**
on 16 prepared Qwen 2B cases. Two of 256 exact readouts changed around
a tie, although observed final candidate acceptance agreed. Original-shape
early-exit verification matched exhaustive acceptance in every case and
skipped only two of 64 probe calls, so its total was still **70.01 s**.
The immediate engineering lesson is to keep the fast stage for ranking
and charge exact verification separately. The most important follow-up
is reducing the number of candidate groups that reach verification,
with held-out tests for candidates that the screen might discard.
[Native evaluation throughput](RECALL_EVALUATION_THROUGHPUT.md)

On eight held-out facts, the fixed group found all three cases with an
audited valid edit in 81.67 seconds of charged stages. Halving found all
three in 169.09 seconds, and the two short screens each missed one. The
screening policies first paid to prepare every group.
[Shortlist comparison and native audit](QWEN_RECALL_SHORTLIST_RESULTS.md)

In a separate rank-two cache experiment, response-aware fitting passed
zero of eight cases on each of two Qwen widths. Norm-matched
reconstruction passed two and one. The fitted target and guard responses
were nearly opposite in both widths and the new paraphrase failed even
on corrected text. [Rank-two CUDA report](QWEN_RESPONSE_RANK_RESULTS.md)

Separating the archive and notebook codes raised rank-two reconstruction
from three to seven joint passes on seven aligned 0.8B cases. It also
changed the apparent local conflict, and the effect depended on the
choice of rival token. Both response-designed writes scored zero. A
reader clamp changed the archive response without reliably increasing
the protected target gain.
[Archive identity and reader evidence](QWEN_ARCHIVE_IDENTITY.md)

With independently qualified records, Qwen3.5-0.8B transferred a shared
write direction directly into seven of nine distinct-code recipients.
One-token and two-token refinements in the crossed basis passed seven
and eight, respectively. A stable-token-prefix port extended the same
experiment to full-attention Qwen2.5-0.5B. Own-basis reconstruction
passed all seven distinct-code recipients, while direct transfer
passed zero and crossed refinement passed one. On five common
qualified pairs, Qwen2.5 retained more of the source write under
geometric projection and achieved fewer direct native passes.
Overlaps quantify one term of a transfer bound. The recipient's
response and finite-edit error need independent measurements.
[Crossed-basis study and transfer bounds](QWEN_CROSSED_ANSWER.md)

The next prospective cohort found no direct-only success. Fixed
recipient-first ordering reached the entire verified coverage on both
checkpoints. Half-dose response probes cost more than even ideal
ordering could recover. Whole-cue replay addressed the actual
verification bottleneck on full-attention Qwen2.5, reducing the fixed
recipient stage from 17.66 to 4.36 seconds at identical readbacks.
The pinned hybrid implementation drops cached recurrent state on the
multi-token path and changed nine direct acceptance decisions.
[Prospective selection, cost bound, and replay audit](QWEN_TRANSFER_SELECTION.md)

A scoped hybrid warm adapter restored the two missing states.
Recurrent-only restoration recovered eight of nine prior direct
passes. Convolution-only restored none, but combining them cut the
maximum comparable margin deviation from 2.0 to 0.125 logits.
Own verification retained all 11 passes at 3.50× speed.
A separate margin-triggered restart recovered the near-tie direct
case and matched every serial readback on the cohort, with
smaller speed gains. Fresh partition tests matched short greedy
continuations on 0.8B and 2B while showing numerical cache drift.
[Hybrid repair, ablations, and Lean transport proof](QWEN_WARM_CHUNK.md)

Post-distractor state transplants found an identity-dependent signal in
the late recurrent band. At a half-strength attention write, the
desired donor beat a dose-matched unrelated donor on 10/11 qualifying
cases at 0.8B and 4/4 at 2B. The late band alone added no complete
canonical passes. In one 2B case the late band raised the new token
against the old token, then the middle band helped it pass the
competing archive token. Near-additive logit changes can therefore
produce a discrete change in complete recall at a decision boundary.
A fresh dose grid showed that adding the late band reduced the
minimum tested attention write on four of seven fully qualified
0.8B cases. It did so on three of four canonical 2B cases, including
the one qualified alternate-wording case. This exchanges six
recurrent-matrix writes for a weaker attention edit.
[Recurrent band factorial and identity controls](QWEN_BOUNDARY_BANDS.md)

The hybrid repair supplies both saved states to the stock cue
forward. On 0.8B, recurrent restoration recovered eight of the nine
serial direct passes while convolution restoration alone recovered
zero. Restoring both reduced cache and logit error and reproduced
the entire own-reconstruction cohort at 3.50× the verification
speed. The remaining direct failure was a BF16 tie. Fresh tests on
0.8B and 2B also measured retained state and greedy continuations
across chunk partitions. [Warm-state repair and transport proof](QWEN_WARM_CHUNK.md)

A second edit after fresh text preserved exact notebook and archive
recall on three dual-wording 0.8B cases and one canonical 2B case at
the stronger combined dose. At the weaker dose the late band added
one complete 0.8B pass. Exact restoration of the write locations
recovered the old answers while leaving measurable differences in
untouched cache regions. This distinguishes rolling back a tested
behavior from rolling back the entire live state. Warm replay of the
second distractor took 0.89 s versus 7.70 s across the qualifying 0.8B
cases and 0.41 s versus 2.83 s on the 2B case, with identical checked
readout tokens. [Sequential edits and matched endpoint controls](QWEN_SEQUENTIAL_BOUNDARY.md)

The four-request local throughput trial separates input reuse from
parallel answer generation. At the same prepared state, width-four
decode raised aggregate throughput from 6.7 to 28.8 tokens/s on 0.8B
and from 5.6 to 24.7 tokens/s on 2B with complete output agreement.
Combining prompt reuse and batching improved full workload time by
3.77× and 4.07×, respectively. The 2B complete path changed one of four
serial answers. The output check matters when choosing a runtime route,
as do queue latency and comparison to an optimized serving baseline.
A paired 2B follow-up kept prompt preparation cold and batched only
generation. It ran 3.13× faster with all 96 output tokens matching.
[Local prompt reuse and decode throughput](QWEN_LOCAL_THROUGHPUT.md)

The rollback experiment has a formal counterpart and a controlled
cross-architecture test. Lean establishes the state dependency needed
for exact partial reset. In nine fitted RNN, GRU, and LSTM checkpoints,
the derivative from the write port to future readouts informs how to
reduce observed residue at matched immediate gain.
The one-path result weakens with a new interlude. A hard immediate
guard preserves one output, and a four-path fit reduces median unseen
residue to 0.748 of the guarded minimum-norm edit, versus 0.816 from
one planned path. The additional probes raise proposal time from
9.09 to 37.02 ms on this host. Six indexed records retain the tested
architectures and conditions. [Recurrent rollback and guarded follow-up](RECURRENT_ROLLBACK_MOTIFS.md)

The native Qwen follow-up used a rank-two attention write, a fixed late
recurrent band, and an exact port reset. A finite-difference fit reduced
the canonical trace on the designed interlude in 5/9 matched 0.8B
cases and 5/5 matched 2B cases. Against a same-length orthogonal control
the 2B win count fell to 2/5. The corresponding unseen-interlude wins
over the anchor were 2/9 and 0/2. One 0.8B write changed a complete live
answer despite meeting the first-token score tolerance. Both results
are indexed as finite native experiments. [Native rollback directions](QWEN_ROLLBACK_DIRECTIONS.md)

The piecewise discovery benchmark tests whether an indexed rule has an
identifiable domain. The initial dictionary found 16/16 aligned switches
and 0/16 moved ones. Local boundary scans recovered 12/16 on a fresh
moved cohort. On a separate equal-query cohort, both targeted lines and
random-query continuous refinement recovered 16/16 and rejected all 32
global and smooth controls as switches. Targeted geometry improved
rollout accuracy and took less fitting time than the tested coordinate
search. The scope is a single planar surface with noiseless active
probes, alongside explicit controls for a jump in slope versus a jump
in curvature. [Piecewise motif discovery and known-boundary checks](PIECEWISE_MOTIF_DISCOVERY.md)

The recurrent line compiler makes composition and learning separately
auditable. A constructed fold reached 4,096 state regions in 12 steps,
while the sampled contracting control stabilized at three. A matched
gate-bias intervention during learning raised the folding teacher's
boundary recovery from 490/2,940 to 1,885/2,940 and left 1,101 unmatched
learned boundaries. Centering the contracting learner produced 60
boundaries with zero matches. In a separate frozen-feature control,
default gate features left the sampled design rank at four. Supplying
the known gate raised it to five and gave numerical-precision one-step
recovery under a direct solve. The scope is controlled recurrent cells
on fixed input schedules and state lines. [Composition, gate learning, and feature solve](RECURRENT_LINE_REGIONS.md)

The boundary direction harvested from a learned recurrent checkpoint
reduced median paired rollout error to 0.088 of scratch on shifted
receivers with 72 fitting samples and a known coordinate map. It
increased error to 4.002 of scratch on unrelated receivers. A Gaussian
quadratic-moment check admitted 1/64 unrelated fits in an independent
cohort. On a third cohort, adding a receiver-only direction search
raised wins from 91/144 to 124/144, while fits above twice scratch error
rose from two to eight. MLIndex keeps the related and unrelated cases,
the supplied chart and whitening assumptions, and the separate tail
metric. [Selective boundary transfer and Lean coordinate laws](RECURRENT_BOUNDARY_TRANSFER.md)

The nonlinear alignment experiment separates raw-state coverage from
feature coverage. A quadratic pullback with 32 broad pairs reached
0.053 of scratch's median paired rollout error on controlled curved
receivers. Axis-only calibration could fit on its own support and
miss the mixed term off it. Selecting four new pairs in the quadratic
feature space recovered 12/16 sparse-pool charts, compared with 0/16
from passive or raw-coordinate acquisition at the same budget. The
confined pool kept all methods at zero. Exact Lean identities explain
the hidden term and bound the tangent residual. [Curved score alignment and probe evidence](NONLINEAR_BOUNDARY_ALIGNMENT.md)

An episode-level calibration of wrong branch margins then let a transferred
score stand in for the exact gate on 70.93% of decisions, with a wrong
accepted decision in 7.23% of matched holdout episodes. A mid-episode rule
change drove that rate to 49.33% under the old calibration. For a signaled
offset revision, spending eight of 264 receiver labels on targeted score
probes raised coverage from 56.63% to 94.61% relative to spending all labels
on recalibration. A state-dependent revision gave a smaller coverage gain.
[Selective gate calibration and revision repair](CALIBRATED_GATE_ROLLOUTS.md)

For recurring fixed schedules, VisuaML can also compile the whole
recurrent computation along a line of starting states. For 51 learned
multi-region cases, 4,096-state batches ran 5.22× faster in the median
after setup and paid back construction after a median of 17 batches.
Single-query batches took a median of 361 calls to break even. The
constructed folding control exhausted the region cap at step 11, exposing
the cost of building a specialized readout that can never be used.
[Batched final-state evaluation and break-even](RECURRENT_LINE_READOUT.md)

The next experiment verified when a short recurrent block returns to its
starting state line. Its proof allows repetitions and switching among
individually certified blocks. Four learned folding cells exceeded the
regional cap on 48-step compilation, while their four-step blocks achieved
a 10.22× median warm speedup against sequential NumPy and paid for setup
within 2–8 batches of 4,096. All eight archived unconstrained cells failed
closure on the tested line. A direct formula for the exact folding
control ran 13.05× faster than generic block reuse.
[Closed recurrent blocks and stronger baselines](CLOSED_RECURRENT_BLOCKS.md)

For unconstrained cells, exact gate inequalities and a weighted
contraction test found full-dimensional invariant boxes in 34 of 40
model-and-schedule cases. A guarded matrix-power readout was 1.59× faster
on median for fresh unit-square states and 53.91× for states presented
after burn-in. The six failures were the wider folding cells. A separate
64-step Jacobian audit showed positive sensitivity and frequent gate
changes even on their bounded trajectories. This connects the runtime
admission boundary to an observed difference in learned dynamics.
[Affine attractor certificates and sensitivity audit](RECURRENT_ATTRACTOR_BOXES.md)

Progressive checkpoints convert those certificates into a cold-start
runtime. They retained just 0.80% of native row-period work on median for
fresh unit-square inputs and 2.39% under a wider input distribution.
Including construction, median speedups across 20 batches were 11.41×
and 7.78× in the 34 certified cases. A prospective selector that timed
every candidate incurred enough profiling cost to reduce its speedups to
1.07× and 1.05×. The fixed schedule therefore offers the stronger tested
short-workload default in this cohort.
[Cold attractor dispatch and full cost ledger](ATTRACTOR_DISPATCH.md)

The Qwen3.5-0.8B and 2B Base experiments apply composition to actual
gated-delta memory operands. Compiling selected reads into an affine map
of incoming memory reproduced native prefill and counterfactual state
replays across 24 head-and-prompt cases. At 32 candidates per batch it
evaluated rank-one edit proposals 3.05× faster than forward factor
transport over 20 batches, including compilation. At matched dose,
guarding three earlier reads retained median target gain of 27.20%
and 23.24% on the two checkpoints. Four live interventions verified the
selected head reads. Their downstream next-token distributions still
changed, with one top-token change.
[Qwen fixed-stream read programs and native edits](QWEN_DELTA_READ_PROGRAM.md)

Composing the read program with downstream gradients exposed a useful
division of labor between the two factors of a rank-one edit. In eight
fresh prompts on the same two checkpoints, a value-side output guard
retained 98.87% of the projected target change at equal dose, versus
26.38% for a key-side guard. The value-side guard reduced first-token
distribution drift in all eight cases against both gain-matched
controls. The next two forced positions improved in only four and three
cases against the respective controls. The first-order constraint is
therefore a local planning tool whose finite-dose and continuation
behavior must be measured separately.
[Downstream Qwen guard experiments and matched controls](QWEN_DELTA_DOWNSTREAM_GUARDS.md)

At matched norm and local target gain, adding three-position guards alone
reduced fitted logit-margin RMS modestly. A native residual correction
with clean gradients cut the median to 0.219, and refreshing gradients
at the finite edit lowered it to 0.084 across six new cases on the two
Qwen checkpoints. The held-out median fell from 0.585 under static
three-position guarding to 0.524 after refresh, with one case worsening.
The benefit of observing the edited-state derivative is larger on
the margins it directly constrains than on later forced positions.
[Continuation correction and held-out results](QWEN_GUARD_REFINEMENT.md)

Frozen rank-four value banks reduced per-prompt planning cost but showed
little behavioral transfer in native greedy decoding. They captured a
median 5.58% of held-out gradient energy versus 3.19% for rank-matched
random banks. At equal dose and target gain, the fitted banks lengthened
no greedy prefix relative to local guarding, tied seven, and shortened
one. Fresh gradients lengthened one of seven comparable prefixes.
The saved, checkpoint-bound value bases and the negative behavioral
results are both indexed.
[Frozen value guard banks and live greedy comparisons](QWEN_GUARD_BANK.md)

On eight new cases selected by clean-margin extremes, one backward
pass through a weighted combination of four margins preserved both
initial greedy tokens in every case. Its total shared prefix was 31
tokens versus 19 for local guarding and 26 for four fresh gradients,
at matched edit dose and target gain. Planning took a median of
2.72 seconds for the weighted pass and 6.86 for separate gradients.
Six weighted edits diverged after passing the initial two-token
check. This gives the inexpensive check an explicit measured scope.
[One-pass native generation guard experiment](QWEN_ONE_PASS_GUARDS.md)

The prospective runtime cascade then measured those checks end to end.
Trying the cold local edit first used two backward passes instead of
eight and lowered median request time from 8.48 to 6.32 seconds,
with six accepted edits and four full matches in either arm.
Reusing the 24-token cache shortened median candidate trials from
1.29 to 1.08 seconds, while added clean preparation raised total
time to 6.84 seconds. A four-token check retained four full matches
with five accepted edits and a median of 8.18 seconds.
[Measured verification cascade and cache-route comparison](QWEN_GUARD_CASCADE.md)

Selective cache ownership cut the initial copy for a 512-token
counterfactual branch from 31.50 MiB to 2.69 MiB on both Qwen
checkpoints. The median fork took about 1.5 ms instead of 13.6–14.7 ms.
Same-kernel selective replay matched the deep-copy reference bit for
bit in 36 trials, with no source mutation. Suffix reuse provided the
larger CPU latency gain across repeated edits, while the selective
fork chiefly reduced the cost of creating each branch.
[Cache fork ownership, isolation checks, and measurements](QWEN_CACHE_FORKS.md)

The shared prefix also enabled batched counterfactual verification.
At 512 prompt tokens and eight edits, the borrowed batch allocated
21.5 MiB initially versus 252 MiB for a dense batch. It was 1.89×
and 2.78× faster than serial verification on the two checkpoints,
respectively. All 96 candidate executions matched both serial greedy
decisions. Native append materialized 253.69 MiB for the full
eight-candidate cache by the end of verification, which bounds the
memory benefit to the initial fork under this kernel.
[Batched cache forks and matched serial verification](QWEN_BATCHED_CACHE_FORKS.md)

Segmented attention kept the old keys and values shared after both
verification forwards. At 512 prompt tokens it reduced private cache
from 253.69 MiB to 159.19 MiB on both checkpoints. All 64 candidate
comparisons across both lengths matched both greedy decisions. CPU
timings did not establish a speedup.
[Shared-prefix attention and native cache comparison](QWEN_SEGMENTED_ATTENTION.md)

With an edit at layer 20, both checkpoints also ran the earlier
decoder layers once for the batch. When all candidates used the same
continuation token, private cache fell from 159.19 MiB to 43.11 MiB.
All 96 paired candidate replays matched the top token at each audited
step, including forced divergence that expanded the earlier state.
[Shared decoder layers and cache expansion on divergence](QWEN_SHARED_TRUNK.md)

Grouped replay extended that sharing to partial divergence. Two token
histories in an eight-candidate batch used 59.70 MiB instead of
159.19 MiB after the first split. Groups stayed distinct when they
subsequently consumed the same token. All 160 candidate-step
comparisons matched the top token across both checkpoints.
[Groupwise sharing and repeated split audit](QWEN_GROUPED_TRUNK.md)

[Scientist-guided protocol](FUNCTIONAL_DISCOVERY_NEXT_PHASE.md)

The desired end state is a library whose entries earn reuse: a mechanism
measured in one system predicts a useful, verifiable action in another,
and the full ledger shows whether we saved compute or avoided damage.
