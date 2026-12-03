# Disjoint edits to a live Qwen cache can interfere

Two cache edits may touch different token positions and still affect the same answer. This benchmark distinguishes swapping already fitted patches from swapping a sequence of writes that re-fit after each update.

## Local experiment

Frozen Qwen3.5-0.8B-Base ran two curated two-record prompts, one naming Austria and one naming Greece. Each started with clean exact recall. The notebook and archive had separate two-token spans. The fitter used the same previously selected attention footprint in both orders, shifting the positions to the applicable record. The country query remained protected.

Each prompt ran notebook then archive and archive then notebook. Both sequences then attempted a stale notebook write, authorized a correction to the notebook, and tombstoned the archive. The external version store provided the current expected values and rejected all four stale attempts without changing its audit digest. The internal archive target for a tombstone was the literal two-token marker “blank entry.” This tests whether the model returns a marker for a deleted record. It does not measure removal of the prior value from every internal state or prompt context.

After each authorized write, the solver proposed a patch against the active cache. Native greedy recall of both records and the country gated publication. On failure, the experiment tried rebuilding from the updated text. Two answer-free continuations were scored separately after the gate. An independent always-rebuild arm got the same current records at each event. The two orders reached identical final values in the version store.

## Fixed payloads and re-fitting

In both prompts, each of the two patches passed its native check when fitted alone against the clean cache. Applying those two fixed patches to the clean cache in opposite orders produced zero measured difference at the edited slots. The combined patches passed **0/2** immediate three-answer checks and **0/4** continuation checks. The country survived in both prompts. The two edits can therefore commute at the level of physical writes and still interfere at readout.

Refitting the second patch on the state left by the first write recovered direct recall in both Greece orders and one Austria order. The other Austria order fell back to reconstruction. In Greece, both orders used accepted patches through both updates and reached the same two requested answers, but differed at both edited spans. The selected-record L2 differences were 5.69 for the notebook and 6.07 for the archive. Each order passed one of two continuation checks after its second write. The slot differences give evidence of path dependence, while the continuation scores give no preference for one order in that fixture.

## Versioned stream results

The first-update row includes both initial record events on all four paths. Each continuation passes only when all three answers are exact.

| Authorized event | Patch admissions | Rebuild fallbacks | Immediate recall after admission or fallback | Held-out recall | Always-rebuild held-out recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initial record updates | 7/8 | 1 | 8/8 | 13/16 | 12/16 |
| Notebook correction | 3/4 | 1 | 4/4 | 7/8 | 4/8 |
| Archive tombstone marker | 4/4 | 0 | 4/4 | 1/8 | 8/8 |
| Total | 14/16 | 2 | 16/16 | 21/32 | 24/32 |

The fitted marker itself was exact on only two of eight continuation reads. On one of those two, the protected notebook answer failed. The country survived all eight. A separate gate for deletion would need to check both suppression of the obsolete answer and continued recall of other records after new text. The active version stamp here records immediate verification only.

Patch-first charged 235.9 seconds for proposal fitting, admission checks, and the two reconstruction fallbacks. Rebuilding and checking after every authorized event took 39.2 seconds. Both figures exclude the shared initial prefill, held-out evaluation reads, and the before-and-after diagnostic probes. These are local wall times from a single run. The two fixtures share the same question forms and probe sentences. They show a concrete failure of independent edit composition and a gap after deletion, with insufficient coverage to estimate rates across models or tasks.

## Reproduce

From `visuaml-client/voxel-replay`, use the local Hugging Face checkpoint identified in the receipt, with Torch, Transformers, and the VisuaML backend importable.

```powershell
python tools/bench_native_version_order.py $qwen evidence/local-s-attention-code-edit.json native-order.json
lean proofs/DisjointRecomputedWrites.lean
```

The receipt preserves the hash of the actual Windows script bytes and records a second hash for the same script normalized to Git's LF line endings.

[Native per-event receipt and indexed motifs](../../visuaml-client/voxel-replay/evidence/local-native-version-order.json) · [Recurrent comparison and the write-order law](DELTA_WRITE_ORDER.md)
