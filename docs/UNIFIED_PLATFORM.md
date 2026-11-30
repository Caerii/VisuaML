# Unified VisuaML

The integration candidate uses the v104 Pocket Forecast Handoff research lineage. The existing Studio, architecture atlas, compiler lab, documentation and research pages remain available alongside the guided tour and presentation playlists.

[Compositional release candidate](COMPOSITIONAL_PLATFORM.md) · [Executable example registry](EXECUTABLE_EXAMPLES.md)

## Run locally

```powershell
pnpm install --frozen-lockfile
pnpm build
pnpm --filter visuaml-client preview --host 127.0.0.1 --port 4173
```

Open http://127.0.0.1:4173 for the platform. The tour, archived V104 replay, and local WASM labs use bundled assets. The live compiler needs the existing Fastify server on port 8787. Replay controls that explicitly request fresh Python execution use the existing fork server on port 4181.

```powershell
$env:VISUAML_PYTHON = (Resolve-Path .venv/Scripts/python.exe).Path
$env:VISUAML_COMPILER_LAB_ENABLED = '1'
pnpm --filter visuaml-client api
```

In another terminal, after installing the Python package with `python -m pip install -e ".[pipeline]"` from the repository root:

```powershell
Set-Location visuaml-client/voxel-replay
$env:PYTHONPATH = '.;../backend'
../../.venv/Scripts/python.exe tools/serve_voxel_forks.py
```

## Reproduce the flagship experiment

From `visuaml-client/voxel-replay` with the installed Python environment:

```powershell
$env:PYTHONPATH = '.;../backend'
../../.venv/Scripts/python.exe tools/replay_pocket_forecast_handoff.py --example
../../.venv/Scripts/python.exe tools/replay_composed_delay.py
npm test
```

The first script executes the archived TorchScript graph, independently checks regional frames and full-world shortest-path arrivals, and verifies the regenerated replay bytes against the archive. The browser renders that archive and links the serialized graph, inlined IR and graph digest.

## Optical handoff

```powershell
.venv/Scripts/python.exe examples/optical_linear.py
.venv/Scripts/python.exe examples/optical_linear.py --plan-only
```

The second command emits a `visuaml.optical-linear.v1` request with the source matrix, the right unitary, real amplitude scales, and the left unitary in execution order. The v1 scope is real, square matrices of 1–64 modes. Verification compares the reconstruction on every port basis vector and checks each unitary. The diagonal step may require attenuation or gain. An optional backend can consume the v1 request and run each unitary in execution order. This is nominal numerical evidence for a bounded example. Hardware calibration, noise, and mesh synthesis need their own evidence.

## Divergent-branch review

[Branch inventory](unified-platform-branch-audit.json) records the v104
baseline, all 177 branch tips, the patch comparisons, and the files
that differ at each tip. At capture, 163 refs were ancestral and
`research/v40-typed-wasm-transitions` contained one patch-equivalent
change. The pre-consolidation bundle and the local `archive/visuaml/`
tags preserve the 13 other refs at their original commits.

| Branch | Disposition on the integration branch |
| --- | --- |
| `v29-native-rope-cache` | Existing native CPU implementation includes the RoPE/cache work and newer kernel selection. Keep the archived revision for reproducing its specific timings. |
| `v30-batched-prefill` | Existing compiler exposes batched prefill and retains the benchmark and scoped evidence. The current probe also measures online attention. |
| `v31-online-attention` | All ten implementation, test, and observation paths already match the v104 baseline. Earlier workflow and documentation revisions remain archived. |
| `v32-semantic-native-codegen` | Current lowering covers the original operations plus v38 reshape, broadcast add, max pool, and explicit convolution geometry. The original evidence stays tied to its producer. |
| `v33-export-evidence-spine` | Export frontend, optimization checks, evidence records, and the research view are already present. Earlier UI and workflow revisions remain archived. |
| `v34-compounding-evidence-library` | The current library retains the catalog and its validation. Earlier navigation and workflow revisions remain archived. |
| `v35-replayable-knowledge-graph` | The current parser accepts the v35 graph and validates the v36 replay extension and its provenance. |
| `v36-full-tree-source-audit` | The full-tree scan and its evidence already match. The original workflow and documentation remain archived. |
| `v36-pretrained-replay-witness` | Preserve the archived numerical witness and use the current v36.1 full-tree discovery. The earlier proof script intersected file-change commits, which missed matching trees. |
| `v58-native-specialization` | Integrated the straight-line C++ specializer, source-step trace, scalar translation checks, and original evidence via the cumulative tier branch. |
| `v58-native-batching` | Integrated the native cache and batch execution, the Wasmtime comparison harness, and original evidence via the cumulative tier branch. |
| `v58-inprocess-llvm` | Integrated the optional LLVM engine, numerical and SMT checks, and original evidence via the cumulative tier branch. |
| `v58-llvm-tiers` | Imported the final cumulative tip `10d03a4` additions, including explicit O0/O1/O2, the calibration and held-out replay tools, and the four original manifests. |

## Optional v58 specializers

Both engines operate on the admitted straight-line i32 WASM subset.
The C++ engine needs a supported POSIX host and C++17 compiler. Install
the LLVM extra to use the in-process engine. The application and the
normal replay CLI retain their existing runner selection.

```bash
python -m pip install -e '.[llvm]'
export PYTHONPATH=visuaml-client/backend
python -m pytest -q \
  visuaml-client/backend/tests/test_native_specialization_v58.py \
  visuaml-client/backend/tests/test_llvm_specialization_v58.py
```

The [native specialization](V58_NATIVE_SPECIALIZATION.md),
[batch execution](V58_NATIVE_BATCHING.md),
[in-process LLVM](V58_LLVM_SPECIALIZATION.md), and
[LLVM tiers](V58_LLVM_TIERS.md) reports contain the proof and replay
commands. The archived manifests retain the original producer commits
and evidence hashes. Tier evaluation remains an explicit experiment.
