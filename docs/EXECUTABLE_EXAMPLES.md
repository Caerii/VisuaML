# Executable examples

Generated from the capability registry and research fixture directories.

## Promoted recipes

### PyTorch projection to optical simulation

How does one rectangular linear layer become unitary, gain, crop and bias stages?

Torch float64 basis comparison and nominal common-gain perturbation.

[Source](../visuaml-client/backend/visuaml/computation.py)

~~~bash
python -m visuaml.computation --output projection.json
~~~

### Pocket forecast handoff

How does changing a forecast alter a learned dispatch?

Archived TorchScript replay over 48 worlds and 192 conditions.

[Source](../visuaml-client/voxel-replay/release/chapters/pocket-forecast-handoff.md)

~~~bash
cd visuaml-client/voxel-replay && PYTHONPATH=.:../backend python tools/replay_pocket_forecast_handoff.py --example
~~~

### WASM checkpoint continuation

Can reference and compiled execution continue from the same checkpoint?

Bounded direct-call WASM profile. Native compiled demo uses a POSIX C++17 toolchain.

[Source](../visuaml-client/voxel-replay/release/README.md)

~~~bash
visuaml-replay demo
~~~

### v58 native and LLVM tiers

When do setup and throughput favor different execution tiers?

Opt-in LLVM and Z3. Scalar pre-optimization IR proof on the admitted subset.

[Source](../docs/V58_LLVM_TIERS.md)

~~~bash
PYTHONPATH=visuaml-client/backend python visuaml-client/backend/scripts/verify_llvm_specialization_v58.py --output /tmp/visuaml-llvm-proof.json
~~~

## Fixture inventory

These source paths form the candidate inventory for future promotion into the executable catalog.

### Replay release examples

- [additive-routing](../visuaml-client/voxel-replay/release/examples/additive-routing)
- [ci](../visuaml-client/voxel-replay/release/examples/ci)
- [comparison-alignment](../visuaml-client/voxel-replay/release/examples/comparison-alignment)
- [comparison-direction](../visuaml-client/voxel-replay/release/examples/comparison-direction)
- [comparison-mappings](../visuaml-client/voxel-replay/release/examples/comparison-mappings)
- [comparison-strength](../visuaml-client/voxel-replay/release/examples/comparison-strength)
- [compiler-divergence-report.json](../visuaml-client/voxel-replay/release/examples/compiler-divergence-report.json)
- [composed-delay](../visuaml-client/voxel-replay/release/examples/composed-delay)
- [compositional-interventions](../visuaml-client/voxel-replay/release/examples/compositional-interventions)
- [computed-argument](../visuaml-client/voxel-replay/release/examples/computed-argument)
- [crossed-routing](../visuaml-client/voxel-replay/release/examples/crossed-routing)
- [delayed-rules](../visuaml-client/voxel-replay/release/examples/delayed-rules)
- [imports](../visuaml-client/voxel-replay/release/examples/imports)
- [intervention-diagnosis](../visuaml-client/voxel-replay/release/examples/intervention-diagnosis)
- [interventions](../visuaml-client/voxel-replay/release/examples/interventions)
- [live-preservation-replay](../visuaml-client/voxel-replay/release/examples/live-preservation-replay)
- [live-tool-interventions](../visuaml-client/voxel-replay/release/examples/live-tool-interventions)
- [margin-transfer](../visuaml-client/voxel-replay/release/examples/margin-transfer)
- [matched-threshold-calibration](../visuaml-client/voxel-replay/release/examples/matched-threshold-calibration)
- [paired-comparison-calibration](../visuaml-client/voxel-replay/release/examples/paired-comparison-calibration)
- [passage-window.json](../visuaml-client/voxel-replay/release/examples/passage-window.json)
- [pipeline](../visuaml-client/voxel-replay/release/examples/pipeline)
- [pocket-checkpoint.json](../visuaml-client/voxel-replay/release/examples/pocket-checkpoint.json)
- [pocket-forecast-handoff](../visuaml-client/voxel-replay/release/examples/pocket-forecast-handoff)
- [routing-subspaces](../visuaml-client/voxel-replay/release/examples/routing-subspaces)
- [suspended-passage-report.json](../visuaml-client/voxel-replay/release/examples/suspended-passage-report.json)
- [tagged-byte-requests](../visuaml-client/voxel-replay/release/examples/tagged-byte-requests)
- [terrain-checkpoint.json](../visuaml-client/voxel-replay/release/examples/terrain-checkpoint.json)
- [terrain-comparison.json](../visuaml-client/voxel-replay/release/examples/terrain-comparison.json)
- [tool-argument-binding](../visuaml-client/voxel-replay/release/examples/tool-argument-binding)

### Voxel replay evidence

- [adaptive-synthesis-v62](../visuaml-client/voxel-replay/evidence/adaptive-synthesis-v62)
- [assembled-loop-v61](../visuaml-client/voxel-replay/evidence/assembled-loop-v61)
- [bidirectional-traces](../visuaml-client/voxel-replay/evidence/bidirectional-traces)
- [bounded-recurrent-store](../visuaml-client/voxel-replay/evidence/bounded-recurrent-store)
- [cartridges](../visuaml-client/voxel-replay/evidence/cartridges)
- [causal-kv-memory](../visuaml-client/voxel-replay/evidence/causal-kv-memory)
- [causal-tensor-assembly](../visuaml-client/voxel-replay/evidence/causal-tensor-assembly)
- [causal-wasm-bridge](../visuaml-client/voxel-replay/evidence/causal-wasm-bridge)
- [checked-decisions](../visuaml-client/voxel-replay/evidence/checked-decisions)
- [checkpoint-prefix-reuse](../visuaml-client/voxel-replay/evidence/checkpoint-prefix-reuse)
- [chromium-timings.json](../visuaml-client/voxel-replay/evidence/chromium-timings.json)
- [compiled-frame-event](../visuaml-client/voxel-replay/evidence/compiled-frame-event)
- [compiled-ordinary-cpu](../visuaml-client/voxel-replay/evidence/compiled-ordinary-cpu)
- [composed-inference](../visuaml-client/voxel-replay/evidence/composed-inference)
- [composed-load-block](../visuaml-client/voxel-replay/evidence/composed-load-block)
- [compositional-synthesis-v64](../visuaml-client/voxel-replay/evidence/compositional-synthesis-v64)
- [constrained-synthesis-v63](../visuaml-client/voxel-replay/evidence/constrained-synthesis-v63)
- [counterexample-search](../visuaml-client/voxel-replay/evidence/counterexample-search)
- [decision-query-policy](../visuaml-client/voxel-replay/evidence/decision-query-policy)
- [decoder-emitted-checkpoint](../visuaml-client/voxel-replay/evidence/decoder-emitted-checkpoint)
- [decoder-execution-loop](../visuaml-client/voxel-replay/evidence/decoder-execution-loop)
- [dependent-synthesis-v65](../visuaml-client/voxel-replay/evidence/dependent-synthesis-v65)
- [evidence-economics](../visuaml-client/voxel-replay/evidence/evidence-economics)
- [frozen-calls](../visuaml-client/voxel-replay/evidence/frozen-calls)
- [frozen-memory-selection](../visuaml-client/voxel-replay/evidence/frozen-memory-selection)
- [frozen-multistep](../visuaml-client/voxel-replay/evidence/frozen-multistep)
- [frozen-recurrent](../visuaml-client/voxel-replay/evidence/frozen-recurrent)
- [frozen-routing-diagnostic](../visuaml-client/voxel-replay/evidence/frozen-routing-diagnostic)
- [frozen-state-reuse](../visuaml-client/voxel-replay/evidence/frozen-state-reuse)
- [fused-frame-retain](../visuaml-client/voxel-replay/evidence/fused-frame-retain)
- [guest-region-plan](../visuaml-client/voxel-replay/evidence/guest-region-plan)
- [guest-rewrite](../visuaml-client/voxel-replay/evidence/guest-rewrite)
- [incremental-optimization-v67](../visuaml-client/voxel-replay/evidence/incremental-optimization-v67)
- [internal-tool](../visuaml-client/voxel-replay/evidence/internal-tool)
- [live-rewrite](../visuaml-client/voxel-replay/evidence/live-rewrite)
- [monitor-program](../visuaml-client/voxel-replay/evidence/monitor-program)
- [operands](../visuaml-client/voxel-replay/evidence/operands)
- [optimization-histories-v68](../visuaml-client/voxel-replay/evidence/optimization-histories-v68)
- [ordinary-effects](../visuaml-client/voxel-replay/evidence/ordinary-effects)
- [paired-routing](../visuaml-client/voxel-replay/evidence/paired-routing)
- [percepta-reproduction](../visuaml-client/voxel-replay/evidence/percepta-reproduction)
- [persistent-evidence-v60](../visuaml-client/voxel-replay/evidence/persistent-evidence-v60)
- [pocket](../visuaml-client/voxel-replay/evidence/pocket)
- [pocket-cellular-automata](../visuaml-client/voxel-replay/evidence/pocket-cellular-automata)
- [pocket-compile](../visuaml-client/voxel-replay/evidence/pocket-compile)
- [pocket-coupled-checkpoint](../visuaml-client/voxel-replay/evidence/pocket-coupled-checkpoint)
- [pocket-demand-region](../visuaml-client/voxel-replay/evidence/pocket-demand-region)
- [pocket-dependency-index](../visuaml-client/voxel-replay/evidence/pocket-dependency-index)
- [pocket-goal-planning](../visuaml-client/voxel-replay/evidence/pocket-goal-planning)
- [pocket-on-demand-trace](../visuaml-client/voxel-replay/evidence/pocket-on-demand-trace)
- [pocket-paired-goals](../visuaml-client/voxel-replay/evidence/pocket-paired-goals)
- [pocket-resident-resume](../visuaml-client/voxel-replay/evidence/pocket-resident-resume)
- [pocket-rust-call](../visuaml-client/voxel-replay/evidence/pocket-rust-call)
- [pocket-shared-recovery](../visuaml-client/voxel-replay/evidence/pocket-shared-recovery)
- [pocket-tape](../visuaml-client/voxel-replay/evidence/pocket-tape)
- [pocket-tape-compiler](../visuaml-client/voxel-replay/evidence/pocket-tape-compiler)
- [pocket-tape-fork](../visuaml-client/voxel-replay/evidence/pocket-tape-fork)
- [pocket-tape-resume](../visuaml-client/voxel-replay/evidence/pocket-tape-resume)
- [pocket-universal](../visuaml-client/voxel-replay/evidence/pocket-universal)
- [pocket-world-inference](../visuaml-client/voxel-replay/evidence/pocket-world-inference)
- [pocket-world-statistics](../visuaml-client/voxel-replay/evidence/pocket-world-statistics)
- [prepared-alu](../visuaml-client/voxel-replay/evidence/prepared-alu)
- [prepared-frame-inputs](../visuaml-client/voxel-replay/evidence/prepared-frame-inputs)
- [prepared-pop](../visuaml-client/voxel-replay/evidence/prepared-pop)
- [prepared-regions](../visuaml-client/voxel-replay/evidence/prepared-regions)
- [proof-payback-v70](../visuaml-client/voxel-replay/evidence/proof-payback-v70)
- [recurrent-evidence-v61](../visuaml-client/voxel-replay/evidence/recurrent-evidence-v61)
- [replay-rc-handoff](../visuaml-client/voxel-replay/evidence/replay-rc-handoff)
- [reusable-evidence-v59](../visuaml-client/voxel-replay/evidence/reusable-evidence-v59)
- [reusable-region-rules](../visuaml-client/voxel-replay/evidence/reusable-region-rules)
- [rolling-context](../visuaml-client/voxel-replay/evidence/rolling-context)
- [rule-portfolio](../visuaml-client/voxel-replay/evidence/rule-portfolio)
- [shared-fork-search](../visuaml-client/voxel-replay/evidence/shared-fork-search)
- [sparse-checkpoint](../visuaml-client/voxel-replay/evidence/sparse-checkpoint)
- [structural-decomposition-v66](../visuaml-client/voxel-replay/evidence/structural-decomposition-v66)
- [synthesized-attention](../visuaml-client/voxel-replay/evidence/synthesized-attention)
- [tensor-programs-research.md](../visuaml-client/voxel-replay/evidence/tensor-programs-research.md)
- [terrain](../visuaml-client/voxel-replay/evidence/terrain)
- [tool-acquisition](../visuaml-client/voxel-replay/evidence/tool-acquisition)
- [two-call-controller](../visuaml-client/voxel-replay/evidence/two-call-controller)
- [uncertain-optimization-v69](../visuaml-client/voxel-replay/evidence/uncertain-optimization-v69)
- [vocabulary-tensor-assembly](../visuaml-client/voxel-replay/evidence/vocabulary-tensor-assembly)
- [voxel-call-checkpoint](../visuaml-client/voxel-replay/evidence/voxel-call-checkpoint)
- [voxel-fork-search](../visuaml-client/voxel-replay/evidence/voxel-fork-search)
- [word-decoder](../visuaml-client/voxel-replay/evidence/word-decoder)
- [word-research](../visuaml-client/voxel-replay/evidence/word-research)

### Backend examples

- [catgrad_comparison.py](../visuaml-client/backend/examples/catgrad_comparison.py)
- [compiler_lab_demo.py](../visuaml-client/backend/examples/compiler_lab_demo.py)
- [compiler_lab_inspector.py](../visuaml-client/backend/examples/compiler_lab_inspector.py)
- [compiler_lab_placement_explorer.py](../visuaml-client/backend/examples/compiler_lab_placement_explorer.py)
- [compiler_perf_bench_v15.py](../visuaml-client/backend/examples/compiler_perf_bench_v15.py)
- [compiler_spike_demo.py](../visuaml-client/backend/examples/compiler_spike_demo.py)
- [create_fixed_models.py](../visuaml-client/backend/examples/create_fixed_models.py)
- [diagnose_models.py](../visuaml-client/backend/examples/diagnose_models.py)
- [effect_program_v7_demo.py](../visuaml-client/backend/examples/effect_program_v7_demo.py)
- [export_evidence_demo_v33.py](../visuaml-client/backend/examples/export_evidence_demo_v33.py)
- [llama_polymorphic_bench_v22.py](../visuaml-client/backend/examples/llama_polymorphic_bench_v22.py)
- [llama_semantic_bench_v20.py](../visuaml-client/backend/examples/llama_semantic_bench_v20.py)
- [llama_template_bench_v23.py](../visuaml-client/backend/examples/llama_template_bench_v23.py)
- [native_cpu_bench_v28.py](../visuaml-client/backend/examples/native_cpu_bench_v28.py)
- [native_cpu_memory_v29.py](../visuaml-client/backend/examples/native_cpu_memory_v29.py)
- [native_cpu_prefill_bench_v30.py](../visuaml-client/backend/examples/native_cpu_prefill_bench_v30.py)
- [native_fx_codegen_demo_v32.py](../visuaml-client/backend/examples/native_fx_codegen_demo_v32.py)
- [native_online_attention_bench_v31.py](../visuaml-client/backend/examples/native_online_attention_bench_v31.py)
- [native_semantic_codegen_demo_v32.py](../visuaml-client/backend/examples/native_semantic_codegen_demo_v32.py)
- [semantic_decoder_bench_v19.py](../visuaml-client/backend/examples/semantic_decoder_bench_v19.py)
- [shared_weights_bench_v24.py](../visuaml-client/backend/examples/shared_weights_bench_v24.py)
- [simple_categorical_example.py](../visuaml-client/backend/examples/simple_categorical_example.py)
- [streaming_kv_bench_v16.py](../visuaml-client/backend/examples/streaming_kv_bench_v16.py)
- [streaming_kv_bench_v17.py](../visuaml-client/backend/examples/streaming_kv_bench_v17.py)
