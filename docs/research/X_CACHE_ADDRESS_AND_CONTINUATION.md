# Does a saved neural edit survive a new request?

This experiment separates lookup, cache restoration, position alignment, and behavioral recall. It uses the two earlier Qwen3.5-0.8B Base teaching edits in their original fixed order. Both edits are recreated from the saved sparse offsets and rechecked on their original prompts. The host receives a typed notebook record key and version. It binds each snapshot to that key, tokenizer, and exact checkpoint, and refuses a snapshot when the key or version differs.

## Fresh cache and position alignment

Each fresh input contains a neutral notebook slot, an archive value, and a country. Neither the original nor requested notebook code appears in the input. The host locates the notebook span through its field and native token boundaries. For changed offsets, the position-aware arm rotates the rotary lanes of the stored keys by the displacement. It leaves the nonrotary lanes and all values intact. Both the additive-offset and the materialized-vector representations are tested with and without rebasing at the same norm cap.

Only one of six newly worded contexts passed the clean baseline screen. It was at the original offset. No sparse method wrote the correct answer there, and explicit text reconstruction also failed on that case. The follow-up uses the previous independently worded contexts whose protected answers were already known. This matters because shifted-token failures cannot be attributed to a positional mechanism when the underlying request itself fails the baseline.

The follow-up recovered three eligible contexts, including two with a four-token shift. All four sparse transport arms scored **0/3** exact notebook answers. Reconstruction passed all three joint reads in each context. As a check on the positional transform, rebasing approximated the key change from a native global shift of the identical token sequence. Across both teaching prefixes and shifts of four and eleven, the residual was 8–14% of the observed key change by L2 norm. This test confirms the transform moves the keys in the expected direction. It leaves quantization and context-dependent features as possible contributors to the residual.

## Continued cache and lookup

For each key, save the original and edited full cache plus its revision. A new request supplies the key and one of three short follow-up phrasings. Its text contains neither notebook code. The restored cache supplies the prior context. Compare correct-key edited and clean states, a deliberately wrong-key diagnostic bypass, reconstruction from corrected text, and the follow-up text alone. The lookup independently rejects the wrong-key file and an unavailable revision when they are presented as authorized versions.

A restored edited cache returned **0/6** requested notebook answers after the short follow-ups, even though its two protected answers remained exact in **6/6**. The correct clean cache also returned no new answer. Rebuilding from the corrected text returned **3/6** notebook answers and passed all three reads in **2/6**. These outcomes are for two teaching keys and three query forms each. The wrong-key diagnostic damaged protected reads as well.

## Cold restore and storage

A second Python process read the saved state and instantiated its native cache layers without reconstructing the source from text. Direct initialization took 0.18 and 0.31 seconds after model load and reproduced the previous restored outputs on all eighteen reads, including the notebook misses. Loading a shared clean snapshot and applying the saved sparse offsets reconstructed the full edited cache **bit for bit in both cases**. The compressed edited snapshots occupied about **8.8 MB per key**. The additional sparse versions took **19,224 and 19,269 bytes** on top of each shared clean snapshot, about **457× less incremental space** than storing another full snapshot.

For one continued request per key, replacing the recurrent buffers with buffers from a neutral prefix lost country recall in both cases. Replacing the attention history with a neutral prefix while retaining the twelve selected records also lost the country in both. These are controlled substitutions under a fixed prefix length. The edited-cache read already missed the desired code in these two requests, so this test identifies disruption to a protected read.

## How long the edited recall lasts

Both restored edits still passed all three reads when queried immediately. With the first intervening token from the same follow-up, both lost the notebook answer while retaining the old archive and country answers. They also missed the notebook at delays of two, four, and nine tokens. Applying the same edit to the clean cache after the intervening tokens gave the same pattern. The corrected-text control recalled the new code at all eight delayed reads, with both protected answers exact at six of them. The test holds the requested answer, record addresses, and follow-up token sequence fixed while changing when the edit is applied.

The continuation-aware editor fits one patch to both the immediate read and the read after one intervening token. For each desired or protected answer, it takes the smaller of the two margins and uses that condition’s derivative for the next proposal. Exact margin and protected-read checks still govern acceptance. Delays of two tokens, four tokens, the full follow-up, and separately worded follow-up text are held out from this optimization.

| Continuation | Original edit, all reads exact | Continuation-aware edit, all reads exact |
| --- | ---: | ---: |
| Immediate | 2/2 | 2/2 |
| One token, included in optimization | 0/2 | 2/2 |
| Two tokens, held out | 0/2 | 2/2 |
| Four tokens, held out | 0/2 | 0/2 |
| Full nine-token follow-up, held out | 0/2 | 1/2 |
| Different follow-up, held out | 1/2 | 1/2 |

The joint optimization ran in 40.4 and 53.2 seconds, with final edit norms of 14.29 and 14.58. The short held-out gains show that the brittle read can be improved by changing the training endpoint. Longer continuations remain inconsistent in this two-key sample.

## Reproduce

Use the checkpoint and the sparse teaching snapshots from the [reversible edit experiment](W_REVERSIBLE_CACHE_AND_TYPED_TRANSFER.md). In `visuaml-client/voxel-replay`, make Python able to import the VisuaML backend. The scripts run serially on the local GPU.

```powershell
$footprint = "evidence/local-s-attention-code-edit.json"
$sweep = "evidence/local-w-reversible-attention.json"
$teaching = "evidence/local-w-typed-attention-transfer.json"
python tools/qwen_portable_cache_address.py $qwen $footprint $sweep $teaching $sparse $registry address.json
python tools/qwen_resume_registry_replay.py $qwen address.json $registry cold.json --footprint $footprint --sweep $sweep --teaching $teaching --sparse $sparse
python tools/qwen_cache_address_followup.py $qwen address.json $registry $footprint $sweep $teaching $sparse followup.json
python tools/qwen_continuation_aware_edit.py $qwen address.json $registry $footprint $sweep continuation-edit.json
```

[Cache addressing](../../visuaml-client/voxel-replay/evidence/local-x-portable-cache-address.json) · [Cold restore](../../visuaml-client/voxel-replay/evidence/local-x-resume-registry-replay.json) · [Delay and native rotary controls](../../visuaml-client/voxel-replay/evidence/local-x-cache-address-followup.json) · [Continuation-aware edit](../../visuaml-client/voxel-replay/evidence/local-x-continuation-aware-edit.json)
