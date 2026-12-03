# Locked Python environment for fast-weight research

The repository root owns the installable `visuaml-replay` package and `uv.lock`. The package's normal runtime dependencies remain separate from the `research` dependency group. The group adds the Transformers version used by the Qwen3.5 research tools; it is not included in the published runtime dependencies. The older `visuaml-client/backend/requirements.txt` pins an incompatible Transformers 4.x stack for legacy client work. Do not combine those requirements with the locked research environment.

From the repository root, create or sync the research environment using a dedicated path. On PowerShell:

```powershell
$env:UV_PROJECT_ENVIRONMENT = 'C:/Github/VisuaML-brain-score-data/uv-research-locked'
uv sync --locked --group research --python 3.12
uv lock --check
```

The environment variable keeps this environment separate from an existing `.venv`. Set it again in each new shell, or choose another dedicated path. `uv sync` can install or remove packages **inside the selected environment** to match the lock; do not point it at an environment whose contents you need to preserve. The lock records dependency versions and package hashes; update it deliberately with `uv lock` after changing dependencies. `--locked` prevents a run from silently updating the lock.

From `visuaml-client/voxel-replay`, explicitly select the root project, since `visuaml-client` has a separate legacy `pyproject.toml`:

```powershell
uv run --project ../.. --locked --group research python -m unittest discover -s tools -p 'test_fast_weight_*.py'
uv run --project ../.. --locked --group research python -m unittest discover -s tools -p 'test_wasm_tensor_memory.py'
uv run --project ../.. --locked --group research python tools/bench_protected_hybrid_stream.py evidence/local-x6-hybrid.pt <output.json>
```

The last command requires the local research checkpoint; the lockfile does not provide model weights, data, LM Studio, GPU drivers, or external services. The research environment was verified on this Windows machine with Python 3.12, CPU Torch 2.9.1, NumPy 2.5.5, Wasmtime 36.0.0 and Transformers 5.5.4. GPU acceleration is not implied. Other optional packages and older studies may need separately declared dependencies or a separate environment; do not assume this group reproduces every historical experiment. See the [protected-write result](PROTECTED_HYBRID_STREAM_RESULTS.md) for the exact local benchmark scope.
