# Reversible native attention edits

Qwen3.5-0.8B Base received eight fresh notebook-code requests. Each original prefix also contained an archive code and country that the edit had to preserve. The editable cache coordinates were the twelve attention records frozen during localization. The optimizer used the original cache and the two requested tokens. A reference run containing the new code was built only after the donor-free arm had been scored.

## Search and commit

The solver measures both desired token margins and the smallest margin in each protected answer. It uses the local Jacobian to propose a correction under a step radius of nine and a total L2 cap of 46. It evaluates proposals on a copy, with up to three backtracking scales. Exact full-vocabulary margins drive acceptance. An all-positive protected margin certifies greedy recall, and a tie triggers a greedy probe for the native tie-break. The solver refreshes the Jacobian after each accepted step. The final greedy read of the new code, archive, and country has to pass before the candidate becomes active.

All eight requests passed the clean baseline. The adaptive edit passed all three final reads on **8/8**, at a median edit norm of **13.36**. Two trials were rejected for protected recall, and the original cache passed its original readouts in every case. Fixed direction, donor direction, and random direction scored **0/8** at the adaptive edit’s realized dose. The unrestricted donor scored **4/8**. Rebuilding from the corrected text scored **6/8** on the same joint recall criterion.

The adaptive search plus final candidate read took a median **25.63 seconds** starting from the original cache. The fixed-direction replay took **7.52 seconds** from an equivalent cached prefix, including one Jacobian. It reproduced the original fixed-control readouts. Rebuilding and reading took **2.49 seconds**, including the corrected prefill. The fixed control uses the first Jacobian’s direction, scaled to the final adaptive norm. Its use of that norm gives it the same dose budget for accuracy comparison. These comparisons establish selective writing within the tested requests and quantify the extra compute it took.

## Typed native admission

A patch carries a checkpoint, prompt fingerprint, exact slot order, vector width, native storage format, and expected cache revision. The data is a bounded array of float32 offsets which the writer applies to copies of the native cache records. The admission check rejects a mismatched request, stale revision, wrong record order, short payload, incompatible format, nonfinite value, or excessive norm before staging candidate data. The active reference and revision advance only after greedy behavioral checks. The checkpoint and prompt identity are supplied by the trusted host.

The same admission code also ran on a local GPT-2 checkpoint. Two nonzero perturbations of actual float32 attention records retained the model’s original greedy answers and committed. Both deliberately requested replacements failed behavior verification, and stale revisions, malformed data, and replayed patches were rejected. This is a portability check for the commit rules across two cache architectures.

## Fresh-context test

Select the first two successful Qwen edits by the original fixture order and repeat the teaching intervention. Save the sparse difference and the actual edited vectors in a typed fast-weight snapshot. For each one, build two new cache sessions from text with a neutral notebook placeholder, a different archive value, and a new distractor. The text contains neither the old nor the new notebook code. One context keeps the notebook token positions. The other shifts them. Attempt a relative edit from the stored difference and a materialized edit from the stored vectors, using the same total norm cap. A failed candidate leaves the fresh session unchanged.

The comparison includes rebuilding from corrected text, giving the answer as a retrieved record, a dictionary lookup, and an output-only adapter fitted on the same teaching request. The small adapter uses at most two vocabulary columns and fits their updates with the archived and country token states as protected anchors. It is a scoped output adaptation baseline. The derived probe asks the model for the first word of the notebook code followed by the last word of the archive code. Its text-rebuild arm measures whether this checkpoint can perform that composition when given the facts directly.

Both teaching edits reproduced. Before each commit, eight native admission controls exercised stale revision, wrong request, wrong native storage type, reordered slots, short payload, incompatible offset type, nonfinite data, and excessive norm. Every control was rejected and the valid write advanced the revision once. Replaying the same patch was rejected. The delta and materialized vectors took approximately 19 KiB per teaching request in the compressed snapshot format. Both output adapters passed all three teaching reads, with 8,208 bytes of stored coefficients and indices each.

Three of the four fresh contexts passed the clean recall screen. The excluded context lost the country answer before any edit. The relative patch, materialized patch, retrieval wording tested here, and the output adapter each returned **0/3** requested notebook answers in the eligible contexts. The typed gate left the active cache intact for every tried transport. The symbolic dictionary returned the requested values exactly, and full text reconstruction passed **3/3** joint memory reads. The model missed the two-part composition on all three rebuilt contexts. This probe therefore leaves downstream computation unresolved even when the model recalls the updated code correctly.

## Reproduce

From `visuaml-client/voxel-replay`, use local Python with the VisuaML backend on its module path and the local Qwen3.5-0.8B Base snapshot. The GPT-2 smoke uses the local `607a30d783dfa663caf39e06633721c8d4cfcd7e` snapshot on CPU.

```powershell
python tools/qwen_reversible_attention.py $qwen evidence/local-s-attention-code-edit.json sweep.json
python tools/bench_fixed_qwen_attention.py $qwen evidence/local-s-attention-code-edit.json sweep.json fixed.json
python tools/qwen_typed_attention_transfer.py $qwen evidence/local-s-attention-code-edit.json sweep.json patches transfer.json
python tools/check_gpt2_typed_cache.py $gpt2 gpt2.json
```

[Eight-request sweep and controls](../../visuaml-client/voxel-replay/evidence/local-w-reversible-attention.json) · [Fixed-direction timing](../../visuaml-client/voxel-replay/evidence/local-w-fixed-attention-timing.json) · [Typed transfer and adapter comparison](../../visuaml-client/voxel-replay/evidence/local-w-typed-attention-transfer.json) · [GPT-2 admission check](../../visuaml-client/voxel-replay/evidence/local-w-gpt2-typed-cache.json)
