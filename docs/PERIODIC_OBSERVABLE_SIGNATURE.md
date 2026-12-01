# Canonical keys for observable dynamics

[The periodic certificate](PERIODIC_OBSERVABLE_CERTIFICATES.md) compares two named systems and either proves they agree or returns an exact counterexample. The new observable form provides an index key. It recognizes the same behavior across hidden coordinate changes, extra hidden state, and repeated copies of the same clock schedule.

## What is identified

For each starting phase, take a named set of input columns and observe the resulting trajectory, including step zero. The signature describes every linear combination of those input columns. Output order and input order are part of the contract. By default phase zero is anchored. If the caller explicitly wants to ignore where the clock is anchored, the API can separately canonicalize cyclic phase rotations.

Equivalence here is equality of the declared observable response. Two systems can share a key while differing internally or on unprobed directions. For external inputs that enter through those same phase-dependent columns, linear superposition extends equal impulse responses to equal zero-state responses. The experiment only verifies the declared impulses and their linear span.

## Why the key is canonical

Lift the phase into the state by placing each native phase in a separate block. One linear step sends a state to the block for the next phase. If the lifted dimension is `D`, looking at the first `D` output steps is sufficient to detect any nonzero observable direction. The rows sourced by successive observations form a growing linear span. Once a complete step adds no rank, taking another step preserves the span. It can have at most `D` independent rows.

For each starting phase, form columns from the output histories reached by each named input after successive time shifts. Keep the earliest independent columns in time and input order. Independence of any collection of columns depends only on their observable histories, so a different hidden basis gives the same choices. Express the next-step columns and initial inputs in those coordinates, and keep their first output rows. The resulting transition, observation, and injection matrices are a canonical minimal realization of the declared response. Trimming exact repetitions from the sequence of phase forms removes invisible clock duplication.

The key hashes the complete canonical payload. Lookup uses the hash to retrieve candidates and checks the payload before treating signatures as equal. The independent positive verifier also proves that the computed form reproduces the source system for every step. Known clock anchors and observer scope still matter.

## Local results

The 12-reference catalogue identified all 48 known circuits after changes of coordinates, added hidden state, and repeated observable periods. All 12 unseen circuits stayed distinct, in agreement with exhaustive pairwise certification. A separate fixture first disagreed at step 14, and the signature kept the pair distinct. On the saved single-threaded run, forming the key and looking it up took a median of 4.47 ms per query against 8.67 ms for exhaustive pairwise certification. Building the 12-reference catalogue took 57.38 ms.

Eighteen saved switching networks trained independently across three settings formed three groups of six. Their native clocks have 16 phases. One group repeats its observable response after eight phases, while the other two require 16. The verifier checked the extracted finite-field recurrences against the signature and matched the rounded network on 2,214 two-lane observations. The scope is the first two output lanes, initial perturbations in the first and last state lanes, and the affine constant. The checkpoint experiment certifies the extracted rounded recurrence within that scope. The numeric network itself was checked by finite rollouts.

The [spectral NAS proposal](https://chatgpt.com/share/6b0e6d2c-4f3c-83ea-aa88-3043c110356e) asks whether a reusable structure found on one problem improves search on another. These signatures give the exact periodic library a way to track independent discoveries of the same behavior. Measuring their effect on held-out search requires a separate matched-budget comparison. The [existing nonlinear attention search](MOTIF_ARCHITECTURE_SEARCH.md) illustrates the distinction: retrieval helped substantially on reused architectures, with a smaller benefit on novel compositions.

## Verification commands

```powershell
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
python visuaml-client/voxel-replay/tools/test_periodic_observable_signature.py --write
python visuaml-client/voxel-replay/tools/test_periodic_observable_signature.py --reload
python visuaml-client/voxel-replay/tools/evaluate_trained_observable_signature.py --write
python visuaml-client/voxel-replay/tools/evaluate_trained_observable_signature.py --reload
```

[Exact fixture receipt](../visuaml-client/voxel-replay/evidence/periodic-observable-signature.json) · [Trained checkpoint receipt](../visuaml-client/voxel-replay/evidence/trained-observable-signature.json)
