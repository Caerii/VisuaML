# Serving Ternary Bonsai on Windows

The `PTQ1_0` and `PQ2_0` files encode ternary weights in Prism-specific layouts. Prism's runtime also applies the activation transform that the weights expect. A stock runtime can read enough GGUF metadata to list the checkpoint and estimate its memory before failing to load its tensors. Prism also publishes a separate `Q2_0` file for upstream llama.cpp b11556 or newer. Use the instructions for the exact GGUF file. [Prism model card](https://huggingface.co/prism-ml/Ternary-Bonsai-2-9B-gguf)

## LM Studio

LM Studio's `lms load --help` lists the settings for a bundled draft head. An installed Prism extension with version `1.0.0` could serve the custom ternary weights on this machine. With the installed `1.1.0` extension, this LM Studio build passed `--mlock`, which the newer Prism server rejected. LM Studio also refused to enable MTP on that extension version. The VisuaML extension reuses the installed 2.84.0 CUDA 12 protocol pack, launches the separately packaged Prism executable, and translates older memory flags to the current CLI. [LM Studio engine changelog](https://lmstudio.ai/changelog/lmstudio)

To set it up on a similar Windows machine, extract the official Windows CUDA 12.4 executable ZIP and the matching CUDA runtime ZIP into one directory. The local test checked both archive hashes against the release asset digests. Build `prism_lms_compat.cs` with the Windows .NET Framework compiler through the installer in `tools`. The derived extension has a separate name and uses the stock pack's version for LM Studio's protocol checks. The engine itself reports its Prism build. [Prism b12232 release](https://github.com/PrismML-Eng/llama.cpp/releases/tag/prism-b12232-f702476)

```powershell
./tools/install_prism_lms_runtime.ps1 -PrismDirectory C:/path/to/extracted/prism
lms runtime select llama.cpp-visuaml-prism-win-x86_64-nvidia-cuda12-avx2@2.84.0
lms server start --bind 127.0.0.1 --port 1234
lms load prism-ml/ternary-bonsai-2-9b-gguf/ternary-bonsai-2-9b-pq2_0-mtp-q8_0.gguf --gpu max --context-length 3072 --parallel 1 --identifier bonsai-9b -y --speculative-draft-mtp --speculative-draft-max-tokens 2 --speculative-draft-min-tokens 0 --speculative-draft-min-continue-probability 0
Invoke-RestMethod http://127.0.0.1:1234/v1/chat/completions -Method Post -ContentType application/json -Body '{"model":"bonsai-9b","messages":[{"role":"user","content":"Repeat this exact sentence three times on separate lines: The red box is next to the blue box."}],"max_tokens":1024,"temperature":0.7,"top_p":0.8,"seed":2026}'
```

`lms log stream --source runtime` can distinguish a generating model from one that actually proposes and accepts draft tokens. The MTP file already contains the draft head. The plain PTQ file uses ordinary decoding. Select the regular LM Studio runtime for other GGUF models after unloading Bonsai. The CLI runtime choice applies by model format.

## Direct server and matched drafting measurement

The official Prism server can also run independently of LM Studio. The benchmark on the RTX 3080 used the same 2.68 GB file, one slot, 3,072-token context, Flash Attention, full GPU offload, greedy sampling with thinking disabled, and a 128-token budget. Each task ran twice in each arm, alternating plain, MTP, MTP, plain. Startup was measured separately, and each process was warmed up before measurement.

```powershell
python tools/benchmark_bonsai_mtp.py C:/path/to/prism/llama-server.exe C:/path/to/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf C:/path/to/output
```

| Task | Plain decode | With drafting | Drafts accepted | Mean wall time, plain → drafting |
| --- | ---: | ---: | ---: | ---: |
| Copy a sentence repeatedly | 125.3 tokens/s | 186.7 tokens/s | 72/76 | 0.762 → 0.573 s |
| Answer a short policy question | 116.0 tokens/s | 151.1 tokens/s | 74/112 | 0.832 → 0.684 s |
| Write an explanation | 135.4 tokens/s | 133.5 tokens/s | 128/248 | 1.203 → 1.246 s |

All four runs generated identical text for each of the three prompts. This sample establishes that the head did work and saved time when its guesses were predictable. It contains two repeats per prompt and cannot establish an average speedup across general workloads. The generation rate excludes prompt processing. Wall time includes the request and prompt processing, with model startup reported separately in the receipt.

## Verified through LM Studio

The new runtime loaded Bonsai 9B, created the MTP draft context, and returned exactly three requested lines over the OpenAI-compatible API. The server accepted 196 of 224 proposed tokens on that request. It used 308 completion tokens, so a 128-token budget truncated an earlier check before the final answer. The held-out cross-model policy pass used the existing 192-token cap and recorded the same failure mode. The direct-server measurements in the table used a template with thinking disabled, which isolates drafting and makes short-answer measurements meaningful.

Bonsai 27B PTQ1_0 also returned the three requested lines through LM Studio, with the installed Prism 1.0.0 runtime and drafting disabled. The newer Prism engine loaded this file but hit the 40-second request timeout on its smoke test. For this installed 27B file, select `llama.cpp-prism-win-x86_64-nvidia-cuda12-avx2@1.0.0` and load `ternary-bonsai-2-27b` with `--no-speculative-draft-mtp`. The legacy runtime completed the full 14-question serving pass as well.

[Bonsai runtime, draft logs and A/B receipt](../../visuaml-client/voxel-replay/evidence/local-p-bonsai-runtime.json)


## Policy comparison with thinking disabled

A follow-up ran the same 14 held-out policy questions and preserved the original prompts, document selection, scoring, and 192-token cap. The direct Prism server ran with `--reasoning off`, first with drafting off and then with drafting on. Both configurations produced parseable answers on all 28 model calls. Their raw answer texts were identical across every matched call. The resolver and static reference compiler still accounted for most correct decisions.

| Arm | Exact answer and citations | Plain wall time | MTP wall time |
| --- | ---: | ---: | ---: |
| BM25 + Bonsai | 1/14 | 16.995 s | 16.644 s |
| Date and scope | 8/14 | 0.0003 s | 0.0003 s |
| Date and scope + Bonsai | 8/14 | 6.602 s | 5.774 s |
| Static references + Bonsai | 10/14 | 4.445 s | 3.789 s |
| VisuaML | 10/14 | 3.901 s | 3.879 s |
| Total | | 31.942 s | 30.086 s |

The 5.8% wall-clock reduction excludes startup and was measured on one pass per configuration. Use it as a descriptive check on this workflow. The alternating three-prompt measurement above better controls order.
