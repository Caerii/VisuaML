# Percepta Transformer VM reproduction

Source pinned to `f13a48f90aa8655f1bcc18c0dcc584f5665702d1`. Built and ran the actual analytically generated transformer weights using the upstream Python runner with the standard KV cache, on one CPU thread. The authored WASM loop initializes word zero to 2, adds 3 four times through load/store and a data-dependent branch, emits byte 14, and halts. An independent Wasmtime run emitted byte 14 and confirmed word zero was 14.

The universal weights matched all 378 tokens of the upstream reference, including the 112-token prefix, across three invocations. The specialized model emitted `out(0e)` and halted. The strict comparison of its execution suffix against the universal reference finds a first raw difference at token index 1, `00'` versus `00`. The test does not discard primed carry tokens. Exact specialized trace equivalence remains an open comparison. The timings use different representations and trace boundaries from the local toy tool benchmark.

## Commands

Use a separate Python 3.12 environment and put the pinned upstream checkout on `PYTHONPATH`. This CPU run used PyTorch 2.10.0+cpu, NumPy 2.5.5, HiGHS 1.13.1, PuLP 3.3.0, PyYAML 6.0.3, ninja 1.13.2 and pybind11 3.1.0. PuLP 4.3.1 was incompatible with the upstream scheduler API. The last two solver pins match the upstream lock.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m transformer_vm.build --save-weights=/tmp/percepta-model.bin
python -m transformer_vm.compilation.compile_wasm /path/to/loop.wasm -o /tmp/percepta-loop
python -m transformer_vm.wasm.reference /tmp/percepta-loop.txt
python /path/to/VisuaML/visuaml-client/voxel-replay/tools/verify_percepta_loop.py \
  /tmp/percepta-model.bin /tmp/percepta-loop
```

The verifier calls the upstream model runner programmatically. The original loop run used a prebuilt WASM input. The Sudoku reproduction below also exercises the C compiler and hull-cache C++ engine.

[Upstream commit](https://github.com/Percepta-Core/transformer-vm/tree/f13a48f90aa8655f1bcc18c0dcc584f5665702d1) · [Results and weights hash](results.json) · [WASM source](loop.wat)

## Full Sudoku through the universal transformer

The benchmark compiles the pinned upstream Sudoku C program with Clang and feeds the same compiled bytes to both variants. The puzzles and expected grids come from the VisuaML Sudoku archive. The upstream reference interpreter supplies an ordered token stream. Each transformer run must match every token through `halt`, and its output must include the independently verified grid. The harness rejects the upstream runner's truncated `PASS` forms.

The optimized C++ engine uses sparse rows for the attention and feedforward projections, preserving the order of the nonzero multiplies. It omits attention heads whose output columns are zero. A second check recognizes heads that always select the newest token. Their fixed query and key rows use an immutable position and a binary marker. The position term dominates the marker, so their winning value is the current token's value. The remaining heads use the original convex-hull cache with the original tie-breaking rules. Both arms use the same weight file and generation protocol.

The saved schedule rebuilt byte-identical FP64 weights locally with PyTorch 2.11.0+cpu. The model has width 38, seven layers, and 19 two-dimensional heads per layer. Of its 133 heads, 90 are unused, 19 select the current token, and 24 require history. The upstream repository stays untouched. The patch is applied to a scratch copy of the pinned C++ source.

```sh
# In the pinned upstream Python environment, with the VisuaML checkout mounted.
python -m transformer_vm.build --plan /path/to/sudoku-plan.yaml --save-weights=/tmp/percepta-model.bin

# Under Linux with GCC and Clang/LLD configured for wasm32.
python /path/to/VisuaML/visuaml-client/voxel-replay/tools/benchmark_percepta_transformer.py \
  --upstream /path/to/transformer-vm --weights /tmp/percepta-model.bin \
  --out /tmp/percepta-sudoku-pair --puzzle classic escargot --rounds 1 --cpu 8
```

The engine timer covers prompt prefill and autoregressive generation. Its throughput numerator includes the input prefix. Weight loading, C compilation, and subsequent full-trace comparison are outside that timer. The harness also records whole-process wall time. Multiple rounds alternate which engine runs first.

Both engines matched all 1,055,417 Classic Sudoku tokens. An earlier WSL2 pair measured 155.30 seconds for stock and 53.49 seconds after omitting zero coefficients and unused heads. With the final patch, the native Windows pair measured 158.88 seconds for stock and 49.16 seconds optimized, a 3.23× speedup on the same pinned logical CPU. These were individual pairs on a shared workstation. The final patch also passed exact full traces for the authored loop and the five other programs in the upstream manifest using native Windows builds of both engines.

On the same workstation, the final optimized transformer solved AI Escargot and matched all 5,781,181 reference tokens, including 37,555 input tokens. The 5,743,626 generated tokens reached `halt` with the expected 81-digit solution. The native Windows retry took 395.52 seconds of prefill and decoding. This was a correctness run on a shared host after interrupted WSL attempts. Process priority changed during the retry. The stock Escargot run did not finish, so the hard puzzle has no paired speedup measurement. The engine attributed 77.6% of the completed run to attention-history operations.

[Measurements and token checks](sudoku-results.json) · [Schedule](sudoku-plan.yaml) · [Engine patch](../../tools/percepta_sparse_projections.patch) · [Benchmark runner](../../tools/benchmark_percepta_transformer.py)

## VisuaML causal decoder

The browser runs the original VisuaML Sudoku WASM binary using an append-only execution history. Stack values, saved slots, control-frame depths, and page words come from earlier commits. Address equality selects the eligible commits and recency selects the winner. The next step follows fixed instruction gates. The default backend indexes the winning commit directly and allocates address pages on demand. The index holds commit positions. Values remain in immutable history, and queries at earlier cutoffs can follow the links between versions.

The native WASM differential test compares every ordered opcode site, the total and per-opcode counts, placements, reversals, return value, and the complete 64 KiB page. It checks Classic, AI Escargot, and a puzzle with no solution. The browser demonstration samples this live run and identifies the previous write used by a read.

The benchmark adapter consumes the same lowered program and prompt as Percepta, then generates the same byte, carry, branch, call, return, output, and halt tokens. The comparison checks every token after timing, including the prompt. This compares compiled causal hard attention against the optimized Percepta tensor-inference engine. The compiled decoder specializes the instruction gates and emits each instruction's deterministic token block together. Percepta evaluates its transformer for each token. The runtime ratio measures the implementations on this protocol and machine.

| Puzzle | Matching tokens | VisuaML direct index | Optimized Percepta |
| --- | ---: | ---: | ---: |
| Classic | 1,055,417 | 40.12 ms | 47.61 s |
| AI Escargot | 5,781,181 | 198.21 ms | 364.80 s |

Both implementations ran on logical CPU 2 on the same Windows workstation at above-normal priority. VisuaML timings are medians of 15 alternating direct-index and map-index pairs. Each Percepta figure is one fully verified native run. Timings exclude reference checking. The direct index was faster in 14 of 15 Classic pairs and 8 of 15 Escargot pairs. The median paired speedups were 1.49× and 1.15× respectively. The Escargot index result varied substantially across pairs. [Raw samples and hashes](causal-sudoku-results.json)

```sh
node --experimental-transform-types /path/to/VisuaML/visuaml-client/voxel-replay/tools/benchmark_causal_sudoku.mts \
  /path/to/escargot.txt /path/to/escargot_ref.txt --rounds=15
```

The native [recursive memory fixture](recursive-memory.wat) exercises nested calls, local restoration, unaligned byte and half-word access, and sign extension. VisuaML and Percepta emit the same 849-token reference trace. Native WASM returns output bytes `[230, 249, 1, 253]`. The compiled decoder also matches the earlier loop and all five non-Sudoku programs from the upstream manifest, including 178,226 tokens for minimum-cost matching.

The independently synthesized TorchScript word transformer now has an opt-in extended vocabulary for wrapping subtraction, signed comparison, and wrapping multiplication. A frozen model generates every token of three new branch and arithmetic cases, with identical results using cached and full attention. Its bit gates also match 292 scalar arithmetic pairs. This tensor model remains a bounded experiment. The full Sudoku result uses the compiled causal decoder.

```sh
python /path/to/VisuaML/visuaml-client/voxel-replay/tools/replay_extended_word_decoder.py
```
