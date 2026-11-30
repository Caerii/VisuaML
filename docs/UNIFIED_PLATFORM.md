# Unified VisuaML

The integration candidate uses the v104 Pocket Forecast Handoff research lineage. The existing Studio, architecture atlas, compiler lab, documentation and research pages remain available alongside the guided tour and presentation playlists.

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

## Branch audit

[Machine-readable branch ledger](unified-platform-branch-audit.json) records the original v104 source commit, all remote branch tips, and patch-equivalence and divergent-path evidence. At capture there were 177 branches, including 163 ancestral refs, one patch-equivalent ref, and 13 divergent refs preserved in the pre-consolidation Git bundle and under local archive/visuaml/ tags.

The v29–v36 alternatives contain native code generation, prefill and attention work, and evidence/replay lines. The four v58 alternatives contain native batching, in-process LLVM, tier-selection and specialization experiments. The ledger lists the remaining commits and paths for each ref. The divergent refs are preserved pending capability-level integration decisions. A unique Git patch does not establish a missing scientific capability.

| Refs | Review outcome |
| --- | --- |
| v29 RoPE cache and v30 batched prefill | Several benchmark scripts and tests already match the spine. Native CPU implementation differences remain, so the original variants stay in the archive pending comparative verification. |
| v31 online attention | All ten changed implementation, test and observation paths match the spine. The four remaining differences are workflow or documentation paths. |
| v32 semantic native code generation | Ten changed paths already match. The native lowering implementation still differs and remains an archived alternative. |
| v33 export evidence, v34 evidence library, v35 knowledge graph | The research pages and evidence models are present. The archived branches retain the earlier presentation and test revisions. |
| v36 full-tree source audit and pretrained replay witness | The archive preserves the original commit identities. The branch ledger records the remaining historical workflow, metadata and client differences. |
| v40 typed WASM transitions | The sole branch-side patch and its resulting file match the spine. |
| v58 native batching, native specialization, LLVM tiers and in-process LLVM | All four have different backend and benchmark record paths. Their results remain associated with their original pinned revisions. |
