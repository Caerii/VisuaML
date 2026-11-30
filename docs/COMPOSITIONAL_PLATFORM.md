# Compositional VisuaML release candidate

The first end-to-end experience follows one rectangular PyTorch projection
through a nominal optical factorization. The browser, Python API and optional
local λλ++ adapter consume identities derived from the same frozen layer and
plan. The affine catalog is an initial adapter for plain linear layers.

## Reproduce the browser example

```bash
python -m pip install -e .
python -m visuaml.computation --list
python -m visuaml.computation --output projection.json
```

```python
import torch
import visuaml as vm

layer = torch.nn.Linear(4, 3, dtype=torch.float64)
computation = vm.import_linear(layer, "projection")
plan = computation.compile_optical()
receipt = plan.verify_basis()
trace = plan.compare((0.75, -0.5, 0.25, 1.0), gain_error=0.05)
```

The browser route is `/computations/affine`. The same recorded scene appears
in the general and photonics playlists. The [example
registry](EXECUTABLE_EXAMPLES.md) generates recipes and a source inventory.
Run `pnpm --filter visuaml-client run docs:capabilities` to regenerate it.

## Computation and handoff contracts

- `visuaml.computation.affine.v1` snapshots a named plain PyTorch linear
  layer, its source dtype, real weight matrix and bias. The mathematical
  contract is y = Wx + b. Reference arithmetic lifts the frozen coefficients
  to Torch float64. The demo source layer also uses float64.
  The typed one-operation graph binds input, weight, bias and output shapes
  and an operation ID back to the computation ID.
- `visuaml.optical-affine.v2` binds the computation ID, square unitary
  stages, nonnegative scales and mode count to a plan ID. The v1
  two-mode recipe remains available. The computation and plan IDs are
  SHA-256 over canonical Python JSON, with sorted keys and compact separators.
  Each dimension is in 1–64. A rectangular operator is embedded into
  max(inputs, outputs) modes, then cropped and given an electronic bias.
- `visuaml.affine-scene.v1` records a finite numerical receipt and ordered
  stage values. Browser playback reads the exported record. A shared
  timeline hook controls both this example and the Pocket forecast replay.
- Plan IDs include the actual factorization. Distinct valid SVD bases,
  signs or rounding across numerical library versions can yield different
  plan IDs for the same source computation. The packaged scene preserves
  its exact accepted factors and events.
- The common gain perturbation scales every singular value by the same
  factor. Its L2 error bound is the absolute gain error times the largest
  singular value times the input L2 norm. Floating-point agreement uses
  a separate tolerance. The model has no calibrated device parameters.
- A bias-only edit reuses the optical factors and changes the computation
  and plan IDs. This is incremental reuse for one edit class.

## Optional λλ++ experiments

Run `python examples/optical_campaign.py --output optical-campaign.json`
from the editable checkout. An optional `--adapter` command accepts an
array of v2 requests over stdin and returns an array of receipts with the
same plan IDs. Each request can be checked through
`visuaml.computation.read_handoff` before invoking opaque backend stages.
The separate local λλ++ adapter executes the two unitary DAG nodes and
compares the resulting columns against the independent source matrix.
Embedding, scales, crop and bias execute on the host.

The campaign covers structured permutations, dense orthogonal operators
and non-unitary dense square and rectangular layers. It records numerical
errors, host preparation time, nominal stage structure, mode counts,
serialized sizes and reuse across the bias edit.

## Formal evidence boundary

The pinned λλ++ checkout is `d44bd2452ccebbccd7ed1651490fb0fb7e1ea6cb`
with Lean 4.35.0. Its source bridge assumes a genuine v44
`SourceSemanticBinding bytes`. `typedRootExact` equates the reified typed
root denotation with the checked DAG denotation.
`identityLeft_path_source_exact` gives equality for an accepted occurrence
edit. `identityLeft_checked_target_exact` also requires an independently
checked target and a proof that its program equals the edited program.

The serial forest theorem `ForestRoot.sound` gives equality between the
current and original serial-program denotations. Its edit theorem
`OccurrenceEdits.sound` assumes `edits.apply source = .ok target`.
The logged dependencies are `propext`, `Classical.choice` and
`Quot.sound`. These are exact matrix denotation statements about the
accepted typed calculus. The affine SVD adapter supplies numerical
evidence. The v58 Z3 receipts concern emitted C++ result expressions
and pre-optimization LLVM scalar IR on the admitted i32 domain.

The [integration baseline](UNIFIED_PLATFORM.md) and its branch review
preserve the original archival evidence. The Phase II parent is
`017bb24da701b68f68dee6b067f7c164117f3cbf`, tree
`13f1e03c7390e72386a87de567c2b3d257a7a125`. The parent backend run recorded
1,319 passed and 11 skipped under WSL. The release candidate remains on
the integration branch.
