# Fitting factual edits for continuation and reuse

Packed adjoints let us fit several independent read branches while keeping the number of reverse passes tied to answer depth. We tested whether that helps acquire a factual edit that survives new text, and separately whether verified edits remain useful over a longer versioned stream.

## Native Qwen acquisition

The five previously screened distinct-archive cases use the frozen cache footprint and four new answer-free continuations. The sentinel is the same answer-free sentence from the earlier refinement study. There are three edit policies and a corrected-text reference.

| Policy | Fitting history |
| --- | --- |
| Direct | Fit only the immediate replacement and protected answers |
| Gated | Start with the direct edit. If the sentinel fails, try the earlier additive bounded correction and require exact native verification |
| Joint fit | Include the direct and sentinel branches in all fitting rounds using packed adjoints |
| Rebuild | Prefill from the text with the replacement inserted |

Joint fitting has six independent read branches with up to two answer-token adjoints. The sentinel path is re-evaluated from the edited cache. Updating its cache only after the sentence would omit the effect of the patch on the sentence itself. Native forward line search checks both contexts' guards, and a final serial direct read gates publishing the edit. The sentinel is also scored separately. The gated arm shares the direct fitting computation, charges its sentinel and any corrective search, and keeps the prior verified cache if correction fails. The direct and joint searches both have a norm cap of 46. The gated correction uses the earlier 3.5 incremental cap.

Each construction timer excludes the four held-out evaluations. The joint and gated arms are compared to immediate fitting on the same cases and later queries. The direct-only version of the new evaluator also checks its initial scores and Jacobian against the prior packed implementation before timing any policy.

### Native results

All five cases passed clean eligibility. Each arm was tested on the same twenty held-out reads.

| Policy | Native direct | Native sentinel | Joint held-out | Both held-out guards | Charged construction |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct packed fit | 5/5 | 1/5 | 11/20 | 17/20 | 85.1 s |
| Direct plus gated refinement | 5/5 | 5/5 | 19/20 | 20/20 | 268.2 s |
| Joint packed fit | 5/5 | 5/5 | 15/20 | 20/20 | 200.1 s |
| Corrected-text rebuild | 5/5 | 4/5 | 19/20 | 19/20 | 28.1 s |

Joint fitting improved on direct fitting, and cost 25% less than the staged gate in this run. It missed four additional held-out answers compared with the gate. The two robust fitting routes passed every fitted sentinel, so the sentinel alone did not distinguish their held-out quality. On Norway, the joint edit failed all four fresh continuations despite exact direct and sentinel answers. The gated variant passed three. The new evaluator exactly matched the direct-only packed derivative on the initial parity check.

The corrected-text construction time in this table includes serial direct and sentinel decoding. This is a different timing boundary from the earlier prefill-only reconstruction figure. The joint and direct solvers use the same per-edit cap, while the gated route can add a small correction after acquiring the seed.

## Long versioned streams in trained hybrids

Nine existing hybrid checkpoints run 18 authorized updates across five active keys and keep nine other records as guards. Some writes delete a value, later updates can restore it, and six stale conflicts per stream are rejected by the authoritative version store before model intervention. Every authorized write is followed by three fresh query charts, with larger chart shifts at later reads within each burst. Both patch policies try up to three candidate doses and require exact recall of the entire current record on the source chart and one fresh verification chart. The fresh evaluation charts are held out from those checks.

The patch-only policy keeps the last latent state when no patch verifies. The repair-and-rebuild policy falls back to rebuilding the whole cache from the authoritative current values when a patch fails. Always rebuilding refreshes the cache on every accepted version. The retrieval control reads the external version store at each recorded version tick. All policies receive the same authoritative write and conflict sequence. Build counts, verification cost, total timed read and edit work, late recall, and deletion recall are separate outcomes.

### Long-stream results

Each training group covers 72 streams, 1,296 accepted writes, 432 rejected stale conflicts, and 3,888 held-out full-record reads. With cross-context edit training, the policy results were:

| Policy | Exact full-record recall | Late half exact | Exact deletions | Full prefills | Timed work |
| --- | ---: | ---: | ---: | ---: | ---: |
| Verified patch only | 1,555/3,888 | 451/1,944 | 202/648 | 72 | 2.94 s |
| Rebuild on patch rejection | 3,615/3,888 | 1,804/1,944 | 639/648 | 196 | 2.81 s |
| Rebuild on every accepted version | 3,862/3,888 | 1,931/1,944 | 648/648 | 1,368 | 4.07 s |
| Exact retrieval from the version store | 3,888/3,888 | 1,944/1,944 | 648/648 | 0 | 1.07 s |

The patch-only policy passed 1,104 early reads and 451 late reads. Retaining a safe old cache after a rejected update preserves that cache's contents, but it can leave an older version active while the authority continues advancing. Later fitting must protect other already-updated keys, so those version gaps matter to later operations. Rebuilding on rejection reduced prefills by 86% and improved late recall markedly. It still missed more held-out reads than always rebuilding. The timing improvement therefore comes with an accuracy gap.

With local-edit training, patch-only, rebuild-on-rejection, and always-rebuild passed 1,439, 3,553, and 3,856 joint reads respectively. Recall-only training admitted no patches under this gate, so its fallback policy rebuilt on every write. All stale attempts were rejected by the version store across the three training groups. Exact retrieval returns structured stored values, and its timing includes version lookup. The comparison leaves natural-language composition on those retrieved values outside scope.

### Certified fields with exact lookup fallback

A separate 24-stream run used the three cross-context checkpoints. After each version change, it established witnesses on the source and verification charts by checking the read against the current version. At a held-out field, it tried the [query-ball certificate](PROSPECTIVE_FACTUAL_REFINEMENT.md) from the nearest valid witness. Uncertified fields were read from the version store. Witnesses were refreshed on each event in this simulation. The Lean theorem states the serving rule with an explicit version match and conditional certificate soundness.

The certificate handled **8,633/18,144 fields** (48%) without a per-field lookup, and every one of those neural values agreed with the authoritative version. Retrieval supplied the other 9,511 fields. All **1,296/1,296** complete reads were exact, including the reads following rejected stale conflicts. Only 29/1,296 complete reads were wholly certified. If a backing store batches all requested fields into one round trip, the observed 48% field coverage avoids only 2.2% of whole-record calls. The certificate path took 10.05 s including fitting and verification. Direct lookup took 0.23 s for the same records. This tests a correctness rule and lookup coverage, with the version labels already available when witnesses are created. It does not establish a faster serving path, and it does not include a costly or remote backing store.

## Reproduce

Run from the voxel replay directory with the local checkpoints and the VisuaML backend on the Python path.

```powershell
python tools/bench_joint_continuation_fit.py $qwen evidence/local-s-attention-code-edit.json joint.json
python tools/bench_hybrid_long_version_stream.py evidence/local-x6-hybrid.pt long-stream.json
python tools/bench_hybrid_certified_version_reads.py evidence/local-x6-hybrid.pt certified.json
lean proofs/CertifiedVersionRead.lean
```

[Native joint-fit receipt and indexed motifs](../../visuaml-client/voxel-replay/evidence/local-joint-continuation-fit.json) · [Versioned-stream results and indexed motifs](../../visuaml-client/voxel-replay/evidence/local-hybrid-long-version-stream.json) · [Certified serving results](../../visuaml-client/voxel-replay/evidence/local-hybrid-certified-version-reads.json)