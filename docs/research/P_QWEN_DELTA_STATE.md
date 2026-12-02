# Testing Qwen's recurrent memory on a local model

Qwen3.8-Flash-Next alternates Gated DeltaNet layers with Qwen Sparse Attention and uses mixture-of-experts blocks. The architecture has a GGUF identifier of `qwen4exp` in the quantized release. Qwen publishes the full checkpoint as Qwen3.8-Flash-Next. One published low-bit GGUF is 66.4 GB before serving overhead. On our machine the RTX 3080 has 10 GiB of VRAM and the system had about 37 GiB of free RAM when measured during this work. We did not test SSD streaming or aggressive expert pruning on Flash-Next. [Qwen model card](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) · [Quantized release](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF)

The local Empero 9B distillation takes teacher traces from Qwen3.8 2.4T and trains a Qwen3.5-9B student. It ran as a 4-bit GGUF in the policy benchmark. Prism's Bonsai 2 27B is a separate, ternary-weight derivative of Qwen3.8-27B. Both supply local hybrid-attention checkpoints. The tensor intervention below uses the official Qwen3.5-0.8B Base checkpoint to measure the recurrent update mechanism shared with the larger family. It leaves sparse attention, experts and the Flash-Next-specific architecture outside the experiment. [Empero model card](https://huggingface.co/empero-ai/Qwen3.8-9B-Distill) · [Prism 27B model card](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf) · [Qwen3.5 Base model card](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base)

## What the model remembers

A full-attention layer keeps stored keys and values from earlier tokens. A Gated DeltaNet layer keeps a fixed-size matrix for each head. At each step it decays the old matrix, then uses the current key and value to adjust what that key would retrieve, updating one outer product. A query reads from the updated matrix. The update happens during inference and lasts for that sequence. The learned projections and other model weights remain fixed. This makes the matrix a place to test whether swapping memory from another context changes the next prediction. [Transformers implementation](https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/models/qwen3_5/modeling_qwen3_5.py)

## Controlled cache swap

Precompute two equal-token-length prefixes that differ in one entity or quoted word, then apply a common ending token by token. Cache swaps start from the same recipient prefix. Run the untouched cache, a donor recurrent-matrix swap, a donor convolution-buffer swap, a donor full-attention KV swap, and an all-cache donor control. For the restoration control, overwrite the donor matrices with the original recipient matrices before continuing. The reported score is the donor answer's logit minus the recipient answer's logit on the next token. Positive changes indicate greater support for the donor answer.

The test excludes pairs that tokenize to different prefix lengths, alter tokenization at the prefix boundary, or have multi-token candidate answers. It uses both swap directions for each retained pair. The arms replace all layers of each cache type, so this test measures causal participation at the mechanism level. It does not identify an individual head or infer which layer first wrote the fact.

## Local result

The RTX 3080 ran the official 0.8B Base checkpoint at revision `dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68` in bfloat16. Transformers used its PyTorch fallback. All 32 directional tests passed the tokenization checks. The 18 recurrent layers each carried a tensor of shape `[1, 16, 128, 128]`. Six other layers stored full-attention keys and values. After restoration, all 32 next-token margins exactly matched their untouched controls.

Each cell is the number of cases in which the swap flipped the preference from the recipient answer to the donor answer, comparing only those two candidate tokens. The untouched cache favored the recipient in all 32 cases.

| Prompt family | Swap recurrent matrices | Swap attention KV | Swap convolution buffers | Use the entire donor cache |
| --- | ---: | ---: | ---: | ---: |
| Capital of a named country | 16/16 | 0/16 | 0/16 | 16/16 |
| Typical color of an object | 6/8 | 1/8 | 0/8 | 8/8 |
| Repeat a quoted word | 1/8 | 7/8 | 0/8 | 8/8 |
| All | 23/32 | 8/32 | 0/32 | 32/32 |

The recurrent swap moved the donor token's logit margin in the donor's favor in 32/32 directions. The mean movement was +9.52 logits, compared with +3.61 after the KV swap and +0.07 after the convolution swap. The division of labor depended on the question. In these prompts, the recurrent cache was especially influential for using context to retrieve a learned fact, while the attention cache was especially influential for repeating text. A cache swap can create a combination of states the model would never encounter naturally. The tests measure a causal effect on two next-token logits and leave full-answer behavior open. The directions use the same 16 pairs twice, so the table is descriptive.

[Per-pair logits and run metadata](../../visuaml-client/voxel-replay/evidence/local-p-qwen-delta-state.json)

```powershell
# Use a local Transformers 5.5.4 environment with PyTorch/CUDA.
python tools/probe_qwen_delta_state.py C:/path/to/Qwen3.5-0.8B-Base C:/path/to/qwen-delta-results.json
```
