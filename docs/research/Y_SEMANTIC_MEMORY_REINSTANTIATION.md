# Recompute a notebook association in its new context

This follows the [continuation experiment](X_CACHE_ADDRESS_AND_CONTINUATION.md). That work isolated an edit that could survive a bit-exact restoration yet lose recall after one intervening token. Positional relocation also failed on the tested independent contexts. The next question is whether saved keys, saved values, or the whole numeric edit need to be recomputed when the recipient context changes.

## X1 · Key/value factorial

The reference edit is synthesized donor-free using the frozen Qwen3.5-0.8B Base checkpoint and the twelve previously localized records. Fresh context text includes a blank notebook marker, a protected archive, and a protected country. The old and new notebook codes are absent from that text. The known requested value is given to the optimizer as target tokens. The stored absolute vectors come from the earlier independent teaching write. Stored keys are position-rebased. For a stored component, take the difference between the rebased stored record and the corresponding recipient record. Match the norm of each key and value block to its recomputed counterpart, and cross their source independently.

| Key source | Value source | Exact new notebook and both protected answers |
| --- | --- | ---: |
| Stored | Stored | 0/3 |
| Stored | Recomputed | 0/3 |
| Recomputed | Stored | 0/3 |
| Recomputed | Recomputed | 3/3 |

The three eligible requests replay the earlier screened contexts, including two physically shifted placements. One of those original four contexts and all four newly authored factorial contexts failed clean recall. The receipts preserve all eight fixture outcomes. Unmodified recipients, matched random directions, initial fixed directions, and matched records extracted from corrected text all scored zero exact joint updates in the eligible cases. The corrected-text rebuild itself passed **3/3**. Recomputing both blocks and verifying took a median **25.97 seconds**, compared with **2.31 seconds** for rebuilding. These comparisons support context-specific recomputation for this footprint and budget. They leave open other learned key and value representations.

The experiment records each eligible recipient's cache vectors, target and guard tokens, first direction, full offset, and exact verification label in a versioned teacher snapshot. Its receipt records the actual iteration outcomes, including rejected trials.

## X2 and X4 · Semantic objects and typed effects

The object binds a record key and version to the checkpoint, tokenizer, footprint, required blank-field marker, precise ordered cache coordinates, storage format, token target, source teaching receipt, snapshot digest, and norm cap. The host binds the object to the recipient's actual tokenized notebook span. It validates the checkpoint and prefix identity, permitted addresses, current cache revision, finite float32 offset shape, and dose. Behavioral approval still comes from native exact readout of the new code and the two protected answers on an isolated candidate. A local structural verification replay exercised seven invalid controls per eligible fixture, including wrong key, stale object or cache versions, foreign checkpoint, wrong token span, invalid coordinate order, and excessive norm.

This object is an external semantic specification for re-instantiating a native edit. The caller resolves the entity and field. The object supplies the desired tokens separately from the fresh text. The typed contract limits the write to the declared records; preservation refers to the finite native behavioral probes.

A further prospective cohort predefines eight independent text shapes per entity and screens them all before running any edits. The first two eligible contexts for each entity are scheduled for an end-to-end comparison of the semantic object, corrected-text reconstruction, prompted retrieval, a small output-only adapter, and symbolic lookup. The full screening denominator is retained alongside the selected requests. The derived probe asks for a two-part result composed from the notebook and archive codes.

Thirteen of sixteen new requests passed baseline screening. The fixed allocation selected four and left nine eligible requests unevaluated. Native re-instantiation passed all three reads on **4/4** selected requests. Corrected-text reconstruction also passed **4/4**. The particular retrieval prompt and the small output adapter passed **0/4** joint reads. External symbolic lookup returned the exact stored string on all four. Every neural arm missed the derived composition, including corrected-text reconstruction. Median native edit-and-verify time was **23.97 seconds**. Corrected-text reconstruction plus the recall and composition reads took **4.81 seconds**. This supports transporting a specification and reconstructing its effect, with an explicit compute cost. The target code remains in the external object.

The native commit now publishes the cache reference and its version together. A probe exception leaves the original pair in place. A second commit can win while an older candidate is being tested; the older candidate then fails the revision check before publication. Focused tests cover both outcomes. This atomic publication is local to the process.

## X3 · Warm-start pilot

The hypernetwork predicts coordinates in a low-rank subspace of previously verified native edits from summaries of the recipient cache vectors and the frozen desired-token embeddings. Training and evaluation are separated by entity. At least two verified teacher examples are required to fit a learned direction. Compare direct prediction, the unconditional mean edit, proposal plus native refinement, scratch optimization, and reconstruction. The predicted edit gets the same typed effect check and native acceptance rule as other candidates. A proposal that loses a protected answer is discarded before refinement.

Only one leave-one-entity-out fold has two verified teachers. This is an exploratory speed measurement with a separately held entity. It cannot establish the distribution of savings or amortization across deployments.

Across the three held-out Serbia contexts, including two prospective confirmation contexts, direct proposals passed **0/3**. All three preserved the guards and served as warm starts. Refinement passed **3/3**, matching scratch optimization. Total online time was **42.84 s** with warm starts versus **74.89 s** from scratch, an observed **43% reduction**. The two verified teacher writes and fitting cost another **56.05 s**. Charging that cost brings the warm-start total to **98.90 s**, so it did not break even on this run. The other fold was excluded because it had one verified teacher.

## Reproduce

Run from `visuaml-client/voxel-replay` with the VisuaML backend available to Python. Use the pinned local checkpoint and earlier [typed transfer snapshots](W_REVERSIBLE_CACHE_AND_TYPED_TRANSFER.md). The CUDA benchmark arms run serially.

```powershell
$footprint = "evidence/local-s-attention-code-edit.json"
$sweep = "evidence/local-w-reversible-attention.json"
$teaching = "evidence/local-w-typed-attention-transfer.json"
python tools/qwen_key_value_factorial.py $qwen $footprint $sweep $teaching $sparse teachers factorial.json
python tools/qwen_memory_object.py $qwen $footprint $teaching $sweep factorial.json teachers objects.json
python tools/qwen_semantic_memory_confirm.py $qwen $footprint $teaching $sweep factorial.json confirm.json
python tools/qwen_hypernetwork_warm_start.py $qwen $footprint $sweep factorial.json teachers warm-start.json
python tools/qwen_hypernetwork_warm_start.py $qwen $footprint $sweep factorial.json teachers prospective-warm-start.json --confirm confirm.json
```

## Remaining phases

X5 needs a longitudinal workload with conflicts, deletions, multiple associations, and unrelated task probes. X6 needs a hybrid attention–recurrent model trained with matched editability supervision. X7 needs generated typed WASM programs that call real tensor operators and a hypernetwork under a measured runtime budget. The current results establish a local comparison of numeric reuse and semantic re-instantiation, which is the prerequisite for making those larger designs interpretable.

[Key/value factorial](../../visuaml-client/voxel-replay/evidence/local-y-key-value-factorial.json) · [Versioned objects and effect checks](../../visuaml-client/voxel-replay/evidence/local-y-memory-objects.json) · [Prospective confirmation](../../visuaml-client/voxel-replay/evidence/local-y-semantic-memory-confirm.json) · [Typed hypernetwork comparison](../../visuaml-client/voxel-replay/evidence/local-y-prospective-warm-start.json)
