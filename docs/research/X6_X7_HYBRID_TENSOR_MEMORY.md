# X6–X8 · Train editable hybrid memory and run typed tensor programs

X6 trains a small hybrid of attention and recurrent delta memory. X7 uses a model-written WASM program to invoke its real tensor operations. X8 runs the trained system across changing versions, tests why the editing behavior transfers, and connects the WASM runtime to model interpretation of written requests.

## X6 · Matched hybrid training

Each architecture reads from an attention record bank and a recurrent delta memory. The same key receives an independent address disturbance in the source and fresh contexts. A bounded update changes the recurrent matrix, while the attention records keep their original values. Three training arms share the same architecture, initialized weights, batches, and step count. Recall-only fits the unedited task. Local edits train exact replacement and guard recall in the source. Cross-context training splits that edit objective between the source and recipient while using the same single-write training examples.

Training sees eight records and one edit. Evaluation includes fourteen records, four sequential edits, and held-out address disturbances at nearly twice the largest training distortion. An episode passes when the same patch makes all requested and protected answers exact in both contexts, at one of the three declared doses. The dose ladder count estimates attempts until the first passing dose. The vectorized evaluation computes every dose for matched benchmarking.

| Training | Four writes, matched contexts | Four writes, shifted contexts | Trials to first passing dose or exhaustion, shifted | Median training |
| --- | ---: | ---: | ---: | ---: |
| Recall only | 0/2,304 | 0/2,304 | 6,912 | 2.21 s |
| Local edit supervision | 2,254/2,304 | 1,823/2,304 | 5,974 | 2.11 s |
| Cross-context edit supervision | 2,256/2,304 | 1,872/2,304 | 5,758 | 2.44 s |

Cross-context training gained 49 joint successes across three seeds under shift, with changes of −6, +2 and +53 per seed. Clean paired recall was 2,269/2,304 versus 2,273/2,304 for local training. At the fixed highest dose, protected-only recall was 1,677/2,304 versus 1,692/2,304. The gain is in finding a dose that jointly satisfies all reads, with a small loss on these separate diagnostics.

## X7 · A model-written WASM tensor program

Local Qwen3-4B Instruct emitted a bounded program in an explicit probe language. It chose to call the hypernetwork first, then try the three named doses in ascending order. A whitelist compiler checks the complete program and emits a no-loop WASM guest. The guest imports only typed callbacks for dose prediction, tensor staging and behavioral verification, and commit. Torch computes the matrix operations. The host validates tensor shape, data type, finite values, and dose before any publish. One candidate can be published. The runtime skips duplicate doses and keeps the previous state if nothing verifies.

On 96 held-out requests, the generated program and both hand-written tensor controllers found **91/96** valid edits. The ascending ladder took 217 tensor probes, while the learned controller and generated program each took 146. In an additional replay, a fixed controller that chose the modal calibration dose first took 148 probes at the same accuracy. Its median time was **3.85 ms**, compared with **4.51 ms** for the handwritten hypernetwork controller and **5.06 ms** for WASM in that replay. The exact dictionary returned **96/96** and took a median **0.069 ms** in the initial comparison.

On the 16 paired requests with actual repeated Qwen program authoring, both arm totals included the shared hypernetwork calibration. The once-generated program took **1.18 s** versus **5.06 s** for repeated authoring, with **15/16** verified edits in each arm. The first observed crossover was the third request. One-time Qwen authoring included validation and compilation. The model was already loaded for both timings. There were no rejected authoring attempts in this measured run. The advantage came from reusing an already generated program. The calibrated static controller was faster for this finite task.

## X8 · Versioned workloads and causal controls

The same guest executes version-qualified updates, second-key writes, deletion, and republication across six-step streams. Each read gets its own fresh address disturbance. A versioned store independently rejects stale requests. A committed offset persists within the synthetic stream and is tested on the fresh address chart at each step. Failure leaves the prior tensor state in place, even when the authoritative store has accepted a newer value. The reconstruction control sees the exact current values from that store.

With the larger context shift, cross-context training reached **638/720** joint reads, versus **618/720** for local edit training and **0/720** for recall-only training. Reconstruction passed **715/720** for the cross-context model. Its fresh deletion reads passed **102/120**, and its unrelated guard set survived **716/720** steps. All stale external writes were rejected. Exact reconstruction continues to be the strongest neural comparator here.

An independent parameter-swap suite isolated two contributors. Changing the trained cross-context model's attention share from about 0.24 back to the recall model's 0.65 reduced four-write success from **1,868/2,304 to zero**. Making the reverse swap rescued **285/2,304** in the recall-only model. The gate is important, and the other trained parameters do substantial work. Raising the cross-context model's address sensitivity to the recall model's value reduced success to **986/2,304**. Giving the locally trained model the cross-context model's lower sensitivity raised it from **1,814 to 1,878** in the same suite. These are scoped causal swaps within the synthetic hybrid.

For a rank-one recurrent write, the change in a protected query's logit difference is bounded by the recurrent read scale times the absolute query–write address alignment times the range of the residual vector. If the original winning margin exceeds that bound, the protected class cannot change under that write. The check certified **30,574 of 31,680** tested protected reads without a counterexample. It applies to the fixed addresses and bounded rank-one updates used here. It is a sufficient condition, so uncovered reads can still pass.

## Natural-language intake

On eleven authored maintenance requests that named records, revisions and replacement codes, Qwen captured the intended structured effect on **9/11**. It misread two writes as lookups. Missing the first write left a revision current and allowed a subsequent conflicting request, despite the version check working as specified. Across twelve independently generated tensor states, the raw interpretation pipeline got **84/132** complete results.

A post-hoc replay uses a simple hard-coded evidence grammar for explicit record names, code literals, and revisions. It rejected both misinterpretations. The corrected replay passed **132/132** complete checks with the same WASM program and tensor states. The handwritten evidence resolver was already sufficient on these requests. This is a diagnostic for separating interpretation from effect authorization and execution, on the same text on which the failure was observed.

## Reproduce

Run from `visuaml-client/voxel-replay` with Torch, Wasmtime, and the VisuaML backend on the Python path. The synthesis and semantic intake commands use local LM Studio with Qwen3-4B Instruct Q4_K_S under the identifier `visuaml-x7`. All tensor workloads ran on CPU.

```powershell
python tools/train_hybrid_editable_memory.py x6.json hybrid.pt
python tools/wasm_tensor_memory.py hybrid.pt x7.json
python tools/wasm_tensor_memory.py hybrid.pt fixed.json --compare-calibrated-default x7.json
python tools/bench_hybrid_memory_lifecycle.py hybrid.pt x7.json x8.json
python tools/bench_hybrid_memory_mechanisms.py hybrid.pt swaps.json
python tools/bench_semantic_wasm_memory.py hybrid.pt x7.json semantic.json
python tools/replay_wasm_semantic_admission.py hybrid.pt x7.json semantic.json guarded.json
```

[Training receipt](../../visuaml-client/voxel-replay/evidence/local-x6-hybrid.json) · [WASM authoring and runtime](../../visuaml-client/voxel-replay/evidence/local-x7-wasm-tensor.json) · [Static dose baseline](../../visuaml-client/voxel-replay/evidence/local-x7-calibrated-default.json) · [Versioned lifecycle](../../visuaml-client/voxel-replay/evidence/local-x8-hybrid-lifecycle.json) · [Mechanism swaps](../../visuaml-client/voxel-replay/evidence/local-x8-hybrid-mechanisms.json) · [Original model intake](../../visuaml-client/voxel-replay/evidence/local-x8-semantic-wasm.json) · [Evidence-checked replay](../../visuaml-client/voxel-replay/evidence/local-x8-semantic-admission.json)
