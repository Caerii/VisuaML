# What state reuse speeds up in local Qwen3.5

Three different costs matter when running small local models. Prompt
processing determines how soon the model can start answering. Autoregressive
decode determines how fast one answer arrives. Aggregate throughput measures
how much work the GPU completes across requests in a given time. This
benchmark isolates each stage and also times complete batches of requests.
If reading the prompt accounts for 10% of total time, removing that stage
entirely can improve the whole request by only 1.11×. Reading a known cue
in one chunk can therefore be transformative for evaluations that mostly
replay inputs, while a long answer can still be dominated by serial decode.

## Method

Four requests share a library handoff log and end with different branch
names. Both checkpoints tokenize them to a 245-token common prefix and a
six-token request-specific suffix. Every request produces 24 greedy tokens.
Prompt preparation compares four cold prefills, one prefix followed by
four separate warm suffixes, and one prefix followed by a batch of four
warm suffixes. Decode starts from the same prepared states at widths 1,
2 and 4. The complete-path comparison runs each request cold in series
or processes the prefix once and batches the four suffixes and answers.

Timings use the same RTX 3080, resident BF16 models, and synchronized
CUDA wall time. Three repetitions rotate order. They include the cache
copying and token readback each path uses. Complete-path timings start
from tokenized inputs and include building the shared prefix. Model load,
tokenization, request queuing and network time are outside the measurement.
The pinned Transformers backend used the PyTorch implementation of the
hybrid recurrent path.

## Measured speed

| Checkpoint | Prepare four prompts, cold / shared serial / shared batch | Decode-only tokens/s, widths 1 / 2 / 4 | Four complete requests, cold serial → shared batch |
| --- | ---: | ---: | ---: |
| Qwen3.5-0.8B Base | 2.38 / 1.50 / 0.84 s | 6.7 / 13.9 / 28.8 | 17.69 → 4.70 s (3.77×) |
| Qwen3.5-2B Base | 2.75 / 1.94 / 1.19 s | 5.6 / 10.0 / 24.7 | 19.87 → 4.89 s (4.07×) |

Decode throughput counts all 96 generated tokens across requests. At
width four, every request still advances one generated position per model
step. All four requests need to be ready together to get the measured
batch rate. The same hardware can complete more work concurrently even
if an individual stream produces tokens at roughly the same pace.

At matched prepared states, all four generated sequences agreed across
decode batch widths on both checkpoints. Over the complete pipeline,
cold serial and shared batch agreed on 4/4 responses at 0.8B and 3/4 at 2B.
The 2B difference started at the first generated token, which depends
on how the prompt was processed. Its serial warm suffix path also
differed from cold serial on one of the four responses. Use measured
speed and output agreement together when deciding which path can replace
the reference. This fixed-length Base checkpoint fixture tests
continuation agreement and does not grade the quality of the notes.

The 2B follow-up processed all four prompts separately with cold prefill
and batched only generation. Across two paired repetitions, it took
6.42 s versus 20.08 s for cold serial (3.13×), with all 96 tokens matching.
This route retained most of the throughput gain while using the
reference prompt preparation.

## How to decide what to reuse

Cache the exact shared prefix for repeated system prompts, documents, and
conversation histories. Qwen3.5's prefix state includes full-attention key
and value entries, convolution tails, and recurrent matrices. The
[warm replay adapter](QWEN_WARM_CHUNK.md) preserves both recurrent inputs
through the chunk forward. Cache identity needs to cover token history,
checkpoint, weights, and any intervention that changed the state. An edit
can change the state reached after subsequent text even when the original
write locations have been reset.

Use queued parallelism for evaluation work. Group independent requests or
candidate edits that are ready now, and measure useful results per second.
For an interactive request, waiting to fill a batch adds latency and should
be charged to the caller. Prefix caching is an established optimization in
serving engines. Compare the research runner with the strongest working
optimized local backend before attributing gains to a new mechanism.
[vLLM prefix caching](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/)

For a single open-ended answer, try drafting several tokens cheaply and
checking them together against the target model. A local template or
matching text already in the prompt can be cheaper than loading a second
model. Count accepted tokens per target call together with draft cost,
verification, cache snapshot, rejected-token replay and fallback. For
Qwen's recurrence, dropping rejected KV entries must also recover the
convolution and recurrent state at the accepted boundary. The benchmark
here measures batching and prefix reuse. Speculative decoding is a
separate experiment with its own acceptance and cost measurements.
[Speculative decoding](https://proceedings.mlr.press/v202/leviathan23a.html)

On an RTX 3080, the practical baseline for an interactive chat is an
optimized local runtime at the same model revision and quantization.
Measure prompt processing, per-stream decode, and concurrent throughput
separately. Evaluate lower precision against the same answer and guard
workload before comparing edited internal states across backends.
[llama.cpp benchmark modes](https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/README.md)

A runtime can choose among these routes using measurements it already
collects. For example, buy a speculative check when its expected
completed tokens times the recent serial time per token exceed the total
draft, check and recovery cost. Choose batch width from queue depth and
request deadlines. Judge the policy on fresh mixed streams containing
long shared prompts, short independent requests, and revisions that miss
the cache. Compare against always-serial, fixed-batch, and always-draft
controls with the same correctness checks and include wasted work on
each fallback.

Structured requests offer a larger opportunity when the operation is
repeated. A model can propose a versioned rule once and call a checked
program for subsequent requests. In the earlier policy workload,
generated WASM answered 46/56 in 8.89 seconds, repeated Qwen answered
7/56 in 44.88 seconds, and the hand-written resolver answered 46/56 in
1.99 milliseconds. Charging failed authoring moved the measured crossover
against repeated Qwen to 22 policy questions. The measurable research
target is the cost of capturing a **new** rule and keeping it correct as
inputs or policies change. Admission needs to account for authoring,
testing, maintenance and requests routed back to the model.
[WASM and hypernetwork policy benchmark](U_WASM_HYPERNETWORK.md)

A compact motif can become an execution shortcut when it replaces an
otherwise expensive computation and meets the caller's correctness
requirement. A low-rank edit that saves storage still needs an execution
plan that spends fewer GPU operations or transfers fewer bytes. Measure
the compiled operation with candidate checking and fallback included.

## Reproduction

Use the CUDA Torch environment and locked Transformers 5.5.4 stack
described in the [warm replay report](QWEN_WARM_CHUNK.md). Run from the
voxel replay directory with a local Qwen3.5 Base checkpoint and a JSON
output path. In the split Windows research environment, import the CUDA
build of Torch before adding the locked site-packages directory.

```powershell
uv run --no-project --python $cudaPython python -c 'import sys, torch, runpy; sys.path[:0] = [sys.argv.pop(1), "tools"]; runpy.run_path("tools/bench_qwen35_decode_throughput.py", run_name="__main__")' $lockedSitePackages $checkpoint $output --device cuda
```

[Throughput runner](../../visuaml-client/voxel-replay/tools/bench_qwen35_decode_throughput.py) ·
[0.8B receipt](../../visuaml-client/voxel-replay/evidence/local-qwen3.5-0.8b-base-decode-throughput-cuda.json) ·
[2B receipt](../../visuaml-client/voxel-replay/evidence/local-qwen3.5-2b-base-decode-throughput-cuda.json) ·
[Cold-prefill control runner](../../visuaml-client/voxel-replay/tools/bench_qwen35_cold_batch_control.py) ·
[Cold-prefill 2B receipt](../../visuaml-client/voxel-replay/evidence/local-qwen3.5-2b-base-cold-batch-control-cuda.json)
