# Which parts of Qwen's memory carry a fact?

A Gated DeltaNet head keeps a small matrix while it processes text. On each token the head decays that matrix, writes a correction using the token's key and value, then reads from the updated matrix using the query. The matrix belongs to the current sequence. These experiments change cached matrices during inference with the checkpoint weights frozen. [Qwen3.5 implementation](https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/models/qwen3_5/modeling_qwen3_5.py)

## Qwen discovery and held-out edit

The prompt stores a two-word notebook code and names a country. From the same edited prefix, one continuation asks for the capital and another asks to reproduce the code. The donor names a different country. After the prefixes, every arm processes the same recipient continuation. Four country pairs in both directions supplied the discovery scores. Six of eight held-out pairs passed the equal-token-length, prefix boundary and single-token candidate checks in both directions. Tokenization exclusions are in the receipt. The two directions of a pair are related observations.

The screen used the official Qwen3.5-0.8B Base checkpoint at revision `dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68` on the RTX 3080. The model has 18 recurrent layers and 16 heads per recurrent layer. The screen separately transplanted each recurrent layer and each of its 288 head matrices. The ranking uses the average movement of the donor-capital logit minus the recipient-capital logit on discovery cases. Layers and heads are zero-indexed.

| Discovery intervention | Mean change in donor margin |
| --- | ---: |
| Layer 20, head 4 | +6.016 logits |
| Layer 16, head 4 | +4.508 logits |
| Layer 17, head 12 | +0.586 logits |
| Layer 20, head 15 | +0.320 logits |
| All heads in layer 20 | +6.359 logits |
| All heads in layer 16 | +4.750 logits |

The held-out intervention uses the top 12 heads from discovery. Its random control draws the same number of other heads in the same layers. Each edit copies only the named recurrent matrices and keeps the recipient's attention keys and values and convolution history.

| Held-out arm | Donor city preferred over recipient | Donor first token is greedy top token | Exact two-word code |
| --- | ---: | ---: | ---: |
| Untouched recipient | 0/12 | 0/12 | 12/12 |
| 12 selected heads | 12/12 | 10/12 | 12/12 |
| 12 random heads, same layers | 0/12 | 0/12 | 12/12 |
| All 288 recurrent heads | 12/12 | 11/12 | 12/12 |

The top-token column compares against the donor even in the clean arm. The recipient city token was greedy top in all 12 clean cases. The 12-head edit raised the paired margin by 17.38 logits on average. This initial test keeps the code identical in donor and recipient.

## When the state changes

The selected matrices carry no donor difference before the two prefixes first diverge. Swapping those same heads immediately after the country token increased the donor margin by 15.66 logits on average. Swapping just after the following period increased it by 17.39. The effect appears on the country token and can grow on the next token, even though both prompts use the same punctuation.

Replacing the selected heads' gated read activations with the clean values on each query token canceled the edit in all 12 cases. This follows the effect into the read path, before the heads are mixed by the output projection. A targeted read restoration can affect later tokens through downstream layers.

## Separate reading and exact-recall controls

An eight-direction diagnostic restored one read activation at a time while keeping the 12 cache edits. Among the 12 selected heads and 12 matched controls, suppressing the effect through layer 20 head 4 reduced the donor margin by 11.27 logits on average. Layer 16 head 4 reduced it by 4.34 and layer 17 head 12 by 1.27. Single-head effects can overlap because downstream reads can depend on earlier ones.

The same eight directions were tested with a different notebook code in the donor. For example, the recipient named Germany and stored `red moon`. The donor named Austria and stored `blue star`. After the edit, the capital continuation generated `Vienna` and the recall continuation still generated `red moon`. The 12-head edit generated the full alternative city and the original two-word code in **7/8** cases. It reproduced the original code in **8/8**, including the one case where the city edit failed. Equal-size random edits produced zero exact alternative cities and retained all eight codes. Swapping all recurrent matrices also gave 7/8 joint success. Exact scoring checks every token in the specified city or code, with the generation length set to that target. The fact and code are queried independently from the same edited prefix.

A second intervention removed only the rank-one write at the country token, leaving the per-head decay and the read that token already computed. Across eight directions, the **selected heads' write deletion moved the margin away from the recipient by 4.43 logits on average**. Deleting the writes of matched heads or deleting the selected heads' writes one token earlier each moved the margin by −0.03 logits. Putting the actual new matrix back reproduced the clean results exactly in all eight directions. Exact code recall was preserved in all eight after blocking the subject-token write. This demonstrates that the selected heads' stored writes help drive the later prediction. Other paths can still carry information about the country.

An exhaustive 288-head read scan on four directions confirmed the same top three readers. Restoring their clean activations individually reduced the donor margin by 9.98 logits for layer 20 head 4, 2.45 for layer 16 head 4, and 1.47 for layer 17 head 12. In those four directions, replacing the entire cache made the model reproduce the donor's code in place of the recipient's, while the targeted edit preserved all four original codes.

At the country-token write, testing the same 24 selected and matched heads individually on four directions again put layer 20 head 4 and layer 16 head 4 first. Deleting their writes moved the margin away from the original capital by 1.24 and 0.97 logits respectively. Layer 17 head 12 was influential in the read scan and had an average write-deletion effect of zero at this token in those four directions. This distinction is conditional on the task, token, checkpoint, and intervention.

The edit applies to the current sequence's cached representation. Because the donor changes the named country, it tests which country's learned capital the model retrieves. The experiment leaves the pretrained associations alone.

## Bonsai transfer

The installed Ternary Bonsai 2 9B PTQ1_0 file runs through the Prism build used for the earlier LM Studio test. For an internal intervention, the experiment calls that engine's C API directly. The ordinary LM Studio API supplies generated text. Prism's native sequence-state API supplies the actual cache bytes. A small C ABI bridge snapshots and restores the recipient's sequence, then replaces bytes only for the selected recurrent S matrices. It validates the serialized header, matrix shapes, and total size. An unchanged partial restore must exactly reproduce the unpatched answer before the results are admitted. [Pinned Prism C API](https://github.com/PrismML-Eng/llama.cpp/blob/prism-b12232-f702476/include/llama.h) · [Pinned recurrent serialization](https://github.com/PrismML-Eng/llama.cpp/blob/prism-b12232-f702476/src/llama-memory-recurrent.cpp)

The Qwen transfer rule takes the three highest-ranking whole-layer interventions from discovery and maps their relative positions among recurrent layers into Bonsai. Head numbers themselves have no established alignment across checkpoints, so this test patches every head in those mapped layers. Bonsai's own discovery uses the same training country group and chooses three layer swaps directly on its engine. The held-out country pairs supply no information to either selector.

The native run loaded all 33 available model layers to GPU and exposed 24 recurrent layers with 32 heads each. The Qwen three-layer prior mapped to Bonsai layers **21, 24 and 26**. Bonsai's own discovery selected **29, 20 and 24**. The random control selected **5, 9 and 0**. Twelve valid held-out directions were scored.

The table uses the stricter donor with a different code. “Flip” means that the donor city token outranks the recipient city token. “Joint” also requires the donor token to be the highest-scoring token in the entire vocabulary and the recipient code to be reproduced exactly. The native Bonsai audit checks the capital's first token.

| Bonsai edit | Mean donor-margin change | Preference flips | Exact original code | Joint success |
| --- | ---: | ---: | ---: | ---: |
| Untouched recipient | 0.00 logits | 0/12 | 12/12 | 0/12 |
| Three random layers | −0.01 logits | 0/12 | 12/12 | 0/12 |
| Three layers mapped from Qwen | +1.71 logits | 0/12 | 12/12 | 0/12 |
| Three layers selected on Bonsai | +5.77 logits | 0/12 | 12/12 | 0/12 |
| All recurrent heads | +8.35 logits | 5/12 | 11/12 | 3/12 |
| Entire donor cache | +17.46 logits | 12/12 | 0/12 | 0/12 |

The causal influence of recurrent state transferred to the second model. The depth prior transferred as a small shift in the right direction. It did not transfer as a reliable sparse edit. The all-cache donor is a positive control for the alternative fact and for the code corruption that a whole-context replacement would cause. An unmodified recurrent-state restore exactly reproduced the clean outputs in all 24 Bonsai cases across both code conditions.

[Raw local results for both backends](../../visuaml-client/voxel-replay/evidence/local-qwen-bonsai-memory-edit.json)

## Reproduce

Use the research Python environment with PyTorch 2.9.1 CUDA and Transformers 5.5.4 for the Qwen runs. The native Bonsai probe uses the Python standard library and Windows MSVC. Build against the Prism checkout pinned to `prism-b12232-f702476` and load the DLLs from the matching release. Run from `visuaml-client/voxel-replay`.

```powershell
python tools/trace_qwen_memory_edit.py C:/checkpoints/qwen35 C:/runs/qwen-edit.json
python tools/localize_qwen_memory_reads.py C:/checkpoints/qwen35 C:/runs/qwen-edit.json C:/runs/qwen-reads.json
python tools/localize_qwen_memory_writes.py C:/checkpoints/qwen35 C:/runs/qwen-edit.json C:/runs/qwen-writes.json
python tools/localize_qwen_memory_reads.py C:/checkpoints/qwen35 C:/runs/qwen-edit.json C:/runs/qwen-all-readers.json --all-heads --cases 4
python tools/localize_qwen_memory_writes.py C:/checkpoints/qwen35 C:/runs/qwen-edit.json C:/runs/qwen-writer-heads.json --head-scan --cases 4

# Run the compiler in an x64 Visual Studio developer shell.
cl /nologo /LD /EHsc /std:c++17 /I C:/prism-source/include /I C:/prism-source/ggml/include /FoC:/runs/prism_bridge.obj tools/prism_memory_bridge.cpp /link /OUT:C:/runs/prism_bridge.dll /IMPLIB:C:/runs/prism_bridge.lib
python tools/probe_bonsai_memory.py C:/runs/prism_bridge.dll C:/prism-runtime C:/checkpoints/Ternary-Bonsai-2-9B-PTQ1_0.gguf C:/runs/qwen-edit.json C:/runs/bonsai-edit.json
python tools/test_prism_memory_state.py
```
