# Indexed motif lookup

The motif catalogue combines records from the switched program and neural network harvests, exact dynamical recurrences, and the checked recurrent hard-attention executor. When present, the architecture-search receipt adds its own records. The catalogue retains each distinct reviewed rule and its source separately so repeated evidence from different systems can be inspected.

The index looks up a record by key or finds records that match an exact ordered signature, a family, an operation, and all requested tags. It indexes those fields separately and starts from the smallest posting list. Queries return records in ingestion order with an optional limit. Exact label matching does not infer a type conversion or guarantee that an explanation applies to a new system.

```python
from motif_index import MotifIndex, SWITCH_SIGNATURE, load_catalog

catalogue = MotifIndex(load_catalog())
records = catalogue.find(
    signature=SWITCH_SIGNATURE,
    operation="affine-update",
    tags=("trained-network",),
    limit=4,
)
```

## Evidence scope and versioning

Each indexed row has an evidence path and, when available, a locator inside its receipt. The snapshot fingerprint hashes the ordered IDs, selectors, and source locators under a versioned format marker. It identifies the catalogue view. The receipt's artifact checksums and original verifier results carry the stronger evidence for a specific model or run.

A search result gives a candidate for review or reuse. Transfer depends on the conditions of its proof or experiment. An exact switched-program recurrence, a match on public outputs, and a witness that rules out a particular intervention have different meanings. The lookup separates the observer, allowed intervention port, arithmetic, evidence kind, and outcome. It preserves the horizon, tolerance, witness radius, and source and target identities. A prior built from source tasks must be frozen before querying against the held-out tasks themselves.

## Transfer queries

```python
numerical = catalogue.find_transfer(
    observer="two-public", port="public", arithmetic="f64",
    evidence="finite-numeric", outcome="match", minimum_steps=96,
)
certified = catalogue.find_transfer(
    observer="periodic-linear:1", port="paired-initial-span", arithmetic="gf17",
    evidence="exact-invariant", outcome="match", minimum_steps=1_000_000,
)
```

The numeric query returns matches of the two public channels across a replay with 96 observations. The accompanying evidence may show that a third, private channel is impossible to reproduce. A restricted-port obstruction applies to its bounded port and fitted observation window. The periodic query requires an independently checked invariant for the specified phase pair and span of paired starting states. The exact negative fixture carries a checked counterexample at step 2. A negative result cannot answer a minimum-coverage query or stand for the absence of a candidate in a broader edit space.

## Local comparison

The benchmark compares every indexed result with an independent scan, including result materialization and stable ordering. It checks duplicate-key rejection, missing selectors, limits, direct key retrieval, equal snapshot hashes for equal inputs, and the behavior of reordered snapshots. Timings are local single-process CPython medians. It reports source-catalogue retrieval separately from a generated 32,768-row fixture that measures lookup scaling, and reports index build time separately. Lookup measurements exclude parsing the source files, training or executing a motif, applying its proof, and retrieving any external data.

```powershell
python visuaml-client/voxel-replay/tools/bench_motif_index.py --write
```

[Benchmark receipt](../visuaml-client/voxel-replay/evidence/motif-index-benchmark.json) Â· [Lookup implementation](../visuaml-client/voxel-replay/tools/motif_index.py)

[Numeric transfer receipts](../visuaml-client/voxel-replay/evidence/observable-intervention-transfer.json) · [Verified periodic fixtures](../visuaml-client/voxel-replay/evidence/motif-index-periodic-evidence.json)

The measured snapshot contains 485 rows, including 326 transfer records, 12 attention motifs, and three exact planar resource obstructions. The attention lookup returned four rows in 6.21 µs median versus 52.19 µs for the scan. The planar lookup returned three proof receipts in 5.55 µs versus 74.97 µs for scan. On the generated fixture, the typed four-selector hit took 0.088 ms versus 7.40 ms, and building the index took 174.9 ms. The limited broad query was 2.77× faster than scan, which could itself stop early. These timings measure metadata access on this machine.

The planar receipts are checked when loaded. Query `PLANAR_SIGNATURE` with the tag `necessary-obstruction` to retrieve the three examples. The type signature names a product of placed binary wires, a planar shared label, and a proof of obstruction to local restriction. The namespace keeps this result distinct from an execution trace or a compatible attention architecture. [Planar tensor-price filter](PLANAR_TENSOR_PRICE.md)
