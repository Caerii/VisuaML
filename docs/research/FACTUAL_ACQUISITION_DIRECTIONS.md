# When a factual edit needs a new search direction

The native Qwen editor verifies exact replacement and protected recall but takes repeated backward passes to acquire an edit. The lower-cost candidate method records one native Jacobian, then searches only in its row span. It uses batched exact forwards for local finite differences and line search, with serial greedy verification before admitting the patch. The comparison asks whether the backward work can be reduced without giving up verified edits or held-out recall.

## Why a local basis can work

For a fixed linearization J, project a candidate orthogonally onto the span of the rows of J. The discarded part is orthogonal to every row, so it changes none of the linearized margins. The projection cannot increase Euclidean edit norm. A minimum-norm solution to any feasible set of linearized margin constraints can therefore be found in that row span. After a finite edit, J can change. The proof tells us which directions can be dropped locally, and which approximation must be checked when carrying that basis forward.

The native benchmark keeps the same Qwen attention footprint, code-token addresses, edit cap, direct checks, and three answer-free held-out continuations. It compares the prior full native solver, the one-Jacobian method and the policy that tries the one-Jacobian method before paying for a full solve. The fast attempt uses four rounds, with finite differences of ±0.8 in each retained basis direction after the initial round. Failed acquisition leaves the clean cache active. Corrected-text reconstruction supplies the conventional reference. Both acquisition timings charge prefill, fitting, and exact direct verification. The fallback timing charges the failed attempt plus the serial solve with one shared prefill.

## Native Qwen acquisition results

Four of the six contexts passed clean eligibility, including two of the four new code cases. Sweden and Germany failed the clean original read. Each eligible context has three new continuation probes. A seed counts only after serial greedy verification of its direct replacement, archive and country answers.

| Policy | Direct seeds | Held-out joint | Charged construction time |
| --- | ---: | ---: | ---: |
| Full serial solve | 4/4 | 6/12 | 104.4 s |
| One Jacobian with batched finite differences | 0/4 | 0/12 | 56.4 s |
| One-Jacobian screen, then full solve on failure | 4/4 | 6/12 | 152.1 s |
| Corrected-text reconstruction | 4/4 | 12/12 | 7.86 s |

The frozen row span had rank five on every eligible case. The fast method still used 32–46 proposed native readouts per case and failed every direct target. The fallback incurred each failed attempt and saved no serial solves. Its native scope preserved the requested guard behavior by retaining the original cache on failure.

### Refresh the native directions in batches

A follow-up refreshes the native Jacobian on each step and scores the line search in one batch. It uses the same four eligible cases, write sites, cap, direct checks, and held-out continuations. This method admitted **3/4** seeds in **80.9 s**, with **6/12** joint held-out reads. The full serial solve admitted **4/4** in **104.4 s**, also with **6/12** joint held-out reads. The methods selected different edits. Batched relinearization passed all three held-out reads on Portugal while the serial result passed one. It did not admit Canada.

After the first accepted move, **70% to 92%** of the new Jacobian's Frobenius norm was outside the initial row span, across the four cases. This is a direct diagnostic of why a correct initial linearization can become a poor restriction later in fitting. An accounting replay that charges the previously measured serial retry for Canada, sharing the clean prefill, totals **105.0 s** for four admitted seeds and **7/12** held-out successes. The retry sequence is reconstructed from the paired receipts. This small comparison does not establish a speed win at matched direct accuracy.

## Controlled address shifts in trained hybrids

The same geometric distinction can be tested with a known fixed-state readout. In nine previously trained hybrid checkpoints, the experiment replaces one value while protecting the entire score vector at three other reads. At the source, the reusable basis is the span of the four relevant addresses. For a new query chart, compare the original write, a new solve restricted to that old basis, a solve after appending just the new target address, and a solve with an unrestricted direction. All four have a norm cap of .65. The fixed-basis and expanded-basis solves protect the current guard addresses.

Across the 3,426 eligible chart reads from edit-trained checkpoints:

| Write geometry | Exact replacement and all three guards |
| --- | ---: |
| Original direction reused verbatim | 1,764/3,426 |
| Refit coefficients in the frozen basis | 3,283/3,426 |
| Append the current target address | 3,350/3,426 |
| Unrestricted refit | 3,366/3,426 |

At the largest chart distortion, the frozen basis retained a mean 90.1% of the unrestricted guarded gain per unit dose. Appending the target address raised this to 98.5%. It passed 1,096 of 1,128 reads versus 1,103 for the unrestricted fit. The paired capacity comparisons never fell when the basis expanded. The recall-only checkpoints passed almost no replacements under the same cap, even after the direction was refreshed. The receptive direction and the dose required by a trained model are separate constraints.

## Reproduce

From the voxel replay directory, use the local Qwen3.5-0.8B Base checkpoint and a Python environment that can import the backend.

```powershell
python tools/bench_factual_acquisition.py $qwen evidence/local-s-attention-code-edit.json acquisition.json
python tools/bench_batched_factual_relinearization.py $qwen evidence/local-s-attention-code-edit.json acquisition.json relinearized.json
python tools/bench_hybrid_frozen_edit_basis.py evidence/local-x6-hybrid.pt frozen-basis.json
```

[Native acquisition trials and motif index](../../visuaml-client/voxel-replay/evidence/local-factual-acquisition.json) · [Batched relinearization receipt](../../visuaml-client/voxel-replay/evidence/local-batched-factual-relinearization.json) · [Hybrid geometry and motif index](../../visuaml-client/voxel-replay/evidence/local-hybrid-frozen-edit-basis.json)
