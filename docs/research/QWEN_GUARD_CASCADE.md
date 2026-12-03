# Time the Qwen guard cascade from prompt to continuation

A short greedy check can reject an edit using observed model behavior.
This benchmark executes the check as part of the request instead of
reconstructing it from a receipt. It also tests whether reusing the
cache at the edit boundary saves enough work to matter.

## Policies

- **Always weighted, cold, two tokens.** Plan a weighted one-pass edit
  for every case and verify its first two greedy tokens.
- **Local first, cold, two tokens.** Verify the cheaper local edit
  first. Compute the weighted gradient only if the local edit fails.
- **Local first, cached, two tokens.** Use the same cascade while
  reusing the unedited 24-token cache for all candidate prefills.
- **Local first, cached, four tokens.** Extend native verification by
  two tokens. The weighted plan still uses the first two positions.

An accepted edit continues from the same cache that produced its last
verified token. A rejected edit stops at the first mismatch. If the
cascade has no accepted edit, generation continues from the independent
clean cache. Coverage counts edited responses separately from such
abstentions.

## Matched measurements

The benchmark screens six new prompts per checkpoint from clean scores
alone, choosing the two tightest and two widest cases. Within each case,
all policies use the same edit site, fixed value projection, norm, and
local scalar target. The value reference is read from the earlier bank
receipt bound to that checkpoint, without using its fitted basis.

The cold route computes the full prompt for each trial. The cached
route builds the prefix once, makes a separate copy for each trial,
and replays the last eight prompt tokens using the existing Qwen warm
chunk adapter. Both routes include their clean preparation, backward
passes, and candidate verification in the decision time. The
end-to-end time also includes decoding from the accepted or abstained
state for up to six generated tokens. Clean cohort screening and
the separate stock-model comparison are experiment overhead outside
each measured request.

The native checker records agreement only for the tested greedy prefix.
The remaining free continuation measures what happens after the check
ends. Every attempted candidate is also audited for its stored memory
edit norm and compiled head-read response.

## Results

| Policy | Median end-to-end time | Backward passes | Accepted edits | Full six-token matches among edits |
|---|---:|---:|---:|---:|
| Always weighted, cold, two tokens | 8.48 s | 8 | 6/8 | 4/6 |
| Local first, cold, two tokens | 6.32 s | 2 | 6/8 | 4/6 |
| Local first, cached, two tokens | 6.84 s | 2 | 6/8 | 4/6 |
| Local first, cached, four tokens | 8.18 s | 4 | 5/8 | 4/5 |

The cold local-first cascade was faster than always weighting in seven
of eight paired requests. Both policies accepted six edits and matched
the entire continuation in four of those six. The cold and cached
local-first two-token policies made identical edit choices and produced
identical token sequences on all eight prompts.

The cached candidate trials were faster in the median, at 1.08 seconds
versus 1.29 seconds for cold trials. Clean preparation increased from
1.79 to 2.73 seconds, raising total request time. The preparation
measurement combines cache copying, warm-chunk replay, and the
other operations in that stage.

Extending the verified prefix to four tokens avoided one acceptance
that later diverged under the two-token check. It also triggered two
additional backward passes. One accepted four-token edit still
diverged at the sixth token. All abstentions resumed the stock
continuation, and the largest compiled read discrepancy across 40
native trials was `6.82e-10`. The warm and cold routes' planned target
scalars differed by at most `2.63e-9`.

The timings are from actual local CPU requests on the two checkpoints.
Each prompt-policy pair ran once, with rotating policy order. The
comparison covers 32-token prefills and six-token continuations.

## Reproduce

Run from `visuaml-client/voxel-replay` with the locked research
environment and the matching local Qwen3.5 Base snapshot.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:HF_HUB_OFFLINE = '1'
uv run --project ../.. --locked --group research python tools/bench_qwen_guard_cascade.py <snapshot> <bank-receipt.json> <output.json>
```

[0.8B receipt](../../visuaml-client/voxel-replay/evidence/local-qwen-guard-cascade-08b.json) ·
[2B receipt](../../visuaml-client/voxel-replay/evidence/local-qwen-guard-cascade-2b.json) ·
[One-pass guard replay](QWEN_ONE_PASS_GUARDS.md)
