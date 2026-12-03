# X5 · Fresh requests after conflicting writes and deletion

The earlier semantic object experiment could reconstruct a verified write in a fresh Qwen cache when the external object supplied the desired code. X5 asks whether that mechanism follows the right fact as versions change, and whether old facts remain available where policy allows them.

## Workload and controls

Two independent synthetic ledgers assign new two-word codes to four invented registry keys. In each stream, the same sequence publishes a fact, replaces it, rejects a conflicting write based on the older version, deletes the active value, rejects a stale revival, and explicitly republishes a different value. Seven fresh requests per stream measure initial recall, current recall after a conflict, memory for a distinct key after an update and a delete, deletion, explicit historical recall, and recall after republication.

The expected answer and revision are declared in the fixture independently of the versioned ledger. A stale update has to leave its digest and logical clock unchanged. Deletion creates a tombstone. A current query renders the tombstone as the two-token answer “no record.” An explicitly historical query can still retrieve the older version. This implements logical deletion from current lookup. History stays available to authorized historical reads in the experimental protocol.

Every neural query starts from a new cache. Its initial text includes an entity key, a blank notebook slot, and two protected answers for the archive and country. It contains none of that stream's authored notebook codes. Three prompt variants are ordered in advance. The first variant that preserves both protected baseline answers becomes the common evaluation input for the neural arms. The receipt retains the scores for every attempted variant. If none qualifies, the native arm abstains and the retrieval arms still run on the first tokenizable input. The report gives intent-to-test and native-eligible denominators.

The comparison uses the following arms.

| Arm | How it answers |
| --- | --- |
| Versioned dictionary | Resolve current state or the requested historical revision and return the exact structured value or tombstone. |
| Retrieval plus reconstruction | Retrieve the authoritative version and place its value or deletion sentinel in the notebook field before prefill. |
| Retrieval plus appended evidence | Append the same authoritative version and status as a verified registry record, then read the model. |
| Semantic object and native editor | Bind the authoritative value or deletion sentinel to the fresh cache, compute a bounded donor-free edit, and commit only after exact greedy verification of all three answers. |
| Unassisted model | Read the blank request before any retrieval or edit. |

The same exact version resolver serves all assisted arms. Stale-write rejection is therefore a property of the shared ledger protocol. The neural comparison measures whether each arm expresses the correct selected state and preserves the other answers. The native optimizer receives target tokens from the external semantic record. Fresh conversation here means a newly prefetched request cache with the model weights frozen. Each neural result records exact notebook, archive, and country recall, and flags decoded competing or superseded codes.

## Primary results

The versioned dictionary matched all **14/14** scripted requests. Ten writes committed and all four stale competing writes were rejected. Independent replay of each ledger recovered the same head digest. The native prompt screen admitted twelve of fourteen requests. Six tokenization failures belong to the two excluded requests, each of which exhausted its three shapes. Three earlier prompt variants failed their protected baseline before a later variant qualified.

| Arm | Notebook value or deletion correct, all requests | Notebook and both guards exact, all requests | All three exact among twelve eligible requests |
| --- | ---: | ---: | ---: |
| Semantic object and native editor | 12/14 | 12/14 | 12/12 |
| Retrieval plus reconstruction | 12/14 | 8/14 | 8/12 |
| Retrieval plus appended evidence | 0/14 | 0/14 | 0/12 |
| Unassisted model | 0/14 | 0/14 | 0/12 |

The dictionary's structured value is scored independently of the model-only guard probes. Reconstruction and native editing agreed on the twelve notebook values, including both deletion sentinels and both historical versions. Reconstruction changed the protected archive answer in four requests. These include both eligible unrelated old-fact reads. The native arm preserved all protected answers in every eligible request. None of the evaluated neural reads emitted a complete superseded or rejected code in place of the requested value.

For the twelve eligible requests, median native edit and verification took **26.47 seconds** from the selected blank cache. Retrieval plus reconstruction and reading took **2.39 seconds**, including a new prefill. Adding the shared screening and lookup stages gives median request times of **29.74 and 4.99 seconds** for the two arms. The dictionary lookup itself took a median of about **37 microseconds** on all fourteen requests. The native improvement is in joint recall on this workload, with a substantially higher cost. The result relies on fresh re-instantiation from an authoritative external object rather than an edit persisting between requests.

## Token-length follow-up

The primary fixture “saffron kettle” encodes as four Qwen tokens and falls outside the original two-token output assumption, so its two old-fact requests were ineligible. Those exclusions remain in the primary denominator. The follow-up keeps the same two-token writable input slot and lets the target have four output tokens. Every target token now supplies a margin and a gradient to the constrained search. It also tests the independently retaught two-token code “golden kettle” on the same two lifecycle reads. This is a targeted follow-up prompted by the primary coverage failure.

The extended native solver passed the clean baseline on both original old-fact queries but failed to produce the four-token answer, so both candidate writes rolled back. Both retrieval arms recovered the original longer value and preserved the archive and country on both follow-up queries. The two-token replacement also failed both native joint reads. Reconstruction recovered the replacement value both times but interfered with the archive. Thus the original coverage exclusion came from token length, while the recovered native failures also depend on the code and context. Including the follow-up on the original longer fact, reconstruction can supply the requested value on all fourteen original queries and preserves both guards on ten. This combined figure includes post-hoc follow-up runs. The native editor preserves both guards on twelve of the fourteen original queries.

## Reproduce

Use the local Qwen3.5-0.8B Base checkpoint and the frozen attention footprint. From `visuaml-client/voxel-replay`, make the VisuaML backend importable through Python.

```powershell
python tools/qwen_lifelong_memory_x5.py $qwen evidence/local-s-attention-code-edit.json x5.json
python tools/qwen_x5_token_length_control.py $qwen evidence/local-s-attention-code-edit.json x5.json length-control.json
python -m unittest discover -s tools -p test_qwen_lifelong_memory_x5.py
```

[Primary timeline and independently replayed ledgers](../../visuaml-client/voxel-replay/evidence/local-z-x5-lifelong-memory.json) · [Four-token and two-token follow-up](../../visuaml-client/voxel-replay/evidence/local-z-x5-token-length-control.json)
