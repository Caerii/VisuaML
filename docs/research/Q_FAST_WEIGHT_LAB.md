# Predicting and editing a model's temporary memory

At each token a Gated DeltaNet head updates a small matrix, then applies it to a query. The matrix is a temporary, input-dependent linear operator. This experiment instruments the actual update, reconstructs it from its inputs, and uses the reconstruction to design an edit with an explicit guarantee for particular reads. The native model then tests whether that guarantee survives as later queries and gates change. [Fast weight programmers](https://proceedings.mlr.press/v139/schlag21a.html) · [Gated DeltaNet](https://arxiv.org/abs/2412.06464)

## Q1 and Q3 · Replay the memory update

In the runtime's key-by-value layout, the prior state is S, the key is k, and the value is v. The decay is α and the write strength is (β). The update has these equivalent forms.

```text
S' = a S + b k (vᵀ - kᵀ aS)
   = A S + B, where A = a(I - b k kᵀ), B = b k vᵀ
read = qᵀ S'
```

A past write's contribution to a later read is calculated by pulling that read's query backward through the realized transitions, then applying the earlier injection to that effective query. Under this decomposition B is the additive injection. Deleting the native error-correcting write would also remove the key-dependent overwrite in A. The two interventions answer different questions.

The official Qwen3.5-0.8B Base checkpoint at revision `dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68` ran in bfloat16 on an RTX 3080 with Transformers 5.5.4 and its PyTorch recurrent path. Three sequences of 13 to 59 tokens and five heads yielded 455 decode-step checks. Float64 reconstruction differed from native post-update state by at most **3.04e-7** per entry. The maximum difference from the native bfloat16 read was **1.91e-6** per entry. The full unrolling used the realized gates and keys with no intermediate cache rounding. Its largest final read error was **5.03e-4** in L2. The recorded cache casts changed intermediate state entries by up to **7.75e-3**. [Pinned Qwen implementation](https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/models/qwen3_5/modeling_qwen3_5.py)

The entropy effective rank of the observed final matrices ranged from **1.01 to 11.13** over the 15 traces. For the five largest final read contributions per trace, a simple recency baseline matched 43 of the 75 positions. Key overlap with the backward-propagated final query matched 30, and gated value magnitude matched 24. The exact contribution is the product of the two factors under the recorded trajectory. That identity explains the recorded read. A simpler approximation combining value magnitude, scalar decay, and overlap with the eventual query matched 50 of the 75 positions. That beat recency on these traces, while using a future query already known from the replay. Predicting which writes matter before observing the query remains open. The median principal angles between rank-four key subspaces one-third of the way through the trace and at its end were 4.0°, 17.3°, 28.1°, and 52.7°. Some directions persisted while others rotated substantially.

I also captured the actual fused CUDA operation on Ternary Bonsai 2 9B PTQ1_0 through the pinned Prism engine. The callback read the normalized queries and keys, values, raw gates, and native head outputs. A separate sequence-state snapshot provided the matrices and convolution buffers before and after each token. In this runtime the stored matrix is transposed and query and key groups are shared across value heads. The verifier used the graph's query-node layer tags to join the two sources. On head 4 of all 24 recurrent layers, 12 positions gave **288** checks, with maximum state error **6.84e-7** and maximum read error **1.23e-7** per entry. These checks cover the recurrent arithmetic and read, with convolution buffers preserved for inspection. They leave projection, convolution arithmetic and residual-stream reconstruction outside this test. [Pinned Prism CUDA kernel](https://github.com/PrismML-Eng/llama.cpp/blob/prism-b12232-f702476/ggml/src/ggml-cuda/gated_delta_net.cu)

## Q2 · Time a causal path

On ten new country directions, I transplanted only the state of layer 16 head 4, then restored its post-gating read to its clean activation at one query token at a time. The source edit shifted the donor-city margin by **3.57 logits** on average. Restoring the read only on the final token, `is`, removed **3.46 logits** of that effect. Restoring all four reads removed the full effect. Applying the same restoration to the untouched state reproduced the clean score in every case.

At `is`, this intervention changed the output of layer 20 head 4 by **1.38** in L2, layer 17 head 12 by **0.34**, and the same-layer comparison head 20:3 by **0.28**. The edit to the earlier head causally influenced later computation in the same forward pass. Intervening on one source output can reach a destination through intervening blocks. These are total effects on the measured readers, with no claim of a direct edge or a complete circuit.

## Q4 · Synthesize a protected state change

Take the donor transplant as an oracle for the desired change at the last factual read. Use the untouched recipient history to pull the factual query and all code queries back to the edit point. Let u be the component of the factual address orthogonal to the span of the protected addresses. A read change d can be implemented with ΔS = u dᵀ / ‖u‖². This is the minimum-Frobenius solution. Each column of the edit must be orthogonal to the protected span. Its dot product with the remaining component u must equal the corresponding element of d. Cauchy–Schwarz gives the smallest column norm when that column is parallel to u. The projected address being zero with a nonzero requested change is an infeasibility witness. For multiple requested reads, the SVD of the stacked query matrix gives either a minimum-norm solution or the irreducible residual.

The recipe used the 12 heads fixed by the previous experiment. Ten of 16 frozen new directions met the single-token answer and equal-token boundary conditions. All cases use a different donor code. The behavioral endpoint is greedy exact city-token generation plus both original code tokens, queried separately from the same edited prefix.

| Edit | Alternative city | Original code | Mean donor margin | Median state change | Median live code-read change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Whole donor matrices | 9/10 | 10/10 | +6.24 | 0.654 | 0.000866 |
| Rank one, unconstrained | 9/10 | 10/10 | +6.02 | 0.0159 | 0.000675 |
| Rank one, protected | 9/10 | 10/10 | +5.99 | 0.0327 | 0.0000967 |
| Rank one, matched random | 0/10 | 10/10 | −11.58 | 0.0327 | 0.000327 |
| Untouched recipient | 0/10 | 10/10 | −11.49 | 0 | 0 |

The protected solve reduced the median live read change about sevenfold compared with the unconstrained edit, while doubling the median perturbation needed. Exact code behavior was at ceiling in both arms. The protected edit used about 5% of the whole-matrix median perturbation. In the fixed float64 system the protected constraints closed near machine precision. Converting the edit to model precision and rerunning the network raised the median protected-read residual from 9.2e-6 on the frozen trajectory to 9.67e-5 on the live network. Later operators can react to a patch, so the certificate applies at the fixed-read level and the behavioral result comes from a separate native test.

I reused the same heads and solver on eight directions from a longer, synthetic policy task. Each prompt included an expired North policy, a current South policy, the current North approver, and a separate code. The untouched 0.8B model generated the correct recipient approver in 1/8 cases. The protected edit, unprotected edit and whole-matrix swap each produced the alternative approver in 0/8, with exact code recall in 8/8 for each. The protected edit still reduced median collateral movement in the measured live reads, from 5.69e-4 to 1.10e-4 versus the unconstrained edit. This test does not establish reliable policy behavior. The intact donor context yielded the desired approver in 1/8 cases. The model's own weak baseline limits what this experiment can say about targeted policy editing.

## Q5 · How addresses collide

A 32-dimensional reference memory stored 4 to 64 associations. Address distribution and decay were varied, with identical address draws paired across decay conditions. At 32 associations and no decay, the top-value retrieval rate fell from **93.0%** for independent addresses to **28.9%** with a shared-direction mixture of 0.5 and **3.1%** at 0.9. At 64 independent associations it was **60.4%**. These are simulated memories with one-hot values and controlled keys.

A full-strength overwrite at the same unit address replaced the earlier value exactly. Two contradictory values assigned to a single fixed address had an irreducible residual of 1/√2. Providing a distinct address for each made the constraints compatible. In the 32-dimensional protection sweep, the median norm cost for a unit read change rose from **1.00** with zero protected queries to **11.78** with 31 independent protected queries. All 32 draws were infeasible when the constraints spanned every direction. This is one concrete link from address geometry to the cost of selective editing.

## Q6 · Same-class Qwen and Bonsai

I ran the installed Qwen3.5-9B Q4_K_M file on the same pinned Prism engine as the prior Ternary Bonsai 2 9B PTQ1_0 run, with the same 512-token context, 12 valid directions, candidate tokens, and edit budgets. Both files have 24 recurrent layers and 32 recurrent heads per layer. The model card identifies Bonsai 2 9B as derived from Qwen3.5-9B. The ordinary Q4 build is itself quantized, and differences in the derivative's weights or training remain confounded with the ternary compression. [Bonsai provenance](https://huggingface.co/prism-ml/Ternary-Bonsai-2-9B-gguf) · [Qwen3.5-9B architecture](https://huggingface.co/Qwen/Qwen3.5-9B)

| Held-out arm, different donor codes | Qwen3.5-9B Q4 | Bonsai 2 9B PTQ |
| --- | ---: | ---: |
| Three layers mapped from the small Qwen, flips | 0/12 | 0/12 |
| Three layers independently selected in each checkpoint, flips | 0/12 | 0/12 |
| All recurrent matrices, flips | 5/12 | 5/12 |
| All recurrent matrices, exact recipient code | 12/12 | 11/12 |
| All recurrent matrices, top donor token and exact recipient code | 5/12 | 3/12 |
| Entire donor cache, flips | 12/12 | 12/12 |

Both models independently ranked layers 29, 20, and 24 first under the frozen discovery rule. Their three-layer effects shifted the donor margin by +4.56 and +5.77 logits respectively, with the equal-budget random controls near zero. Every unmodified restore reproduced the original output. The ordinary 9B build reproduced the sparse failure and broad-state effect seen on Bonsai. This weakens the hypothesis that the earlier 0.8B-to-Bonsai gap is specific to ternary compression. It does not isolate model scale or establish head alignment.

## Q7 · Operations with evidence

| Operation | Representation | Evidence and scope |
| --- | --- | --- |
| Write and overwrite | Rank-one delta correction with learned key and value | Reconstructed native state update on sampled heads. Exact replacement at a repeated unit address in the reference memory. |
| Retain or erase | Decay times a directional overwrite | Exact conditional replay with fixed gates. Cache rounding affects the full unroll. |
| Read | Contract a query with the current matrix | Native reconstruction and the token-specific source-read intervention. |
| Protect a read | Project the requested address off the protected span | Analytic feasibility, local residual, and native collateral effects recorded separately. |
| Route between heads | Restore the upstream read on a chosen token and measure later activity | Total causal effect on two downstream readers. Direct mediation remains unmeasured. |

These operations are known mathematical templates. Their measured head and token effects are checkpoint-specific. Automatic motif harvesting requires prospectively identifying an operation and reproducing its role on independent task families.

## Q8 · A small trainable comparison

I trained four CPU memory operators on the same authorized-overwrite tasks for three seeds, with 38,400 training tokens per model and the same optimizer budget. All models learned a 16-dimensional address for each of 32 keys. Each task gave them a stream of key, value, and authorization triples, then asked for the latest authorized value of one key. The attention baseline learned recency and authorization weights. All arms learned their own address embeddings and write or authorization weights. The recurrent variants differed in how they accumulate, overwrite, or decay stored values.

| Model | 8 events, /1,536 | 24 events, /1,536 | 48 events, /1,536 | Mean CPU training seconds | Mean CPU eval seconds, 48 events |
| --- | ---: | ---: | ---: | ---: | ---: |
| Attention | 1,536 | 1,204 | 862 | 0.35 | 0.012 |
| Additive memory | 1,429 | 1,207 | 961 | 0.62 | 0.067 |
| Delta memory | 1,534 | 1,484 | 1,331 | 1.05 | 0.140 |
| Gated delta memory | 1,534 | 1,450 | 1,195 | 1.19 | 0.149 |

The overwrite rule generalized best to longer streams in this pilot. Extra learned decay hurt long-stream accuracy under this objective. These are small one-query memories trained on a rule with explicit authorization flags, with matched exposure and unequal wall cost. The result leaves open whether the advantage survives equal-time tuning, alternate attention baselines, richer representations, or a full language model.

## Research status

The arithmetic, causal-path test, protected edits, capacity experiment, and training pilot share reproducible local receipts. Persistent cross-sequence learning, automatic motif harvesting, and a wider circuit map are open. Realistic nonstationary workflow selection and adaptive Bonsai drafting remain separate from these memory experiments. The prior policy benchmark matched a strong static resolver. None of the tests here evaluated Flash-Next.

## Reproduce locally

Run from `visuaml-client/voxel-replay`. Use the pinned Qwen snapshot with Transformers 5.5.4, PyTorch 2.9.1 CUDA and NumPy. Run the large models serially. The native bridge uses the public headers and CUDA Windows binaries from Prism `prism-b12232-f702476`. Compile it in an x64 Visual Studio developer prompt using the [existing bridge build recipe](QWEN_BONSAI_MEMORY_EDIT.md#reproduce). The graph callback activates only for the explicit native audit.

```powershell
python tools/test_fast_weight_math.py
python tools/test_prism_memory_state.py
python tools/qwen_fast_weight_lab.py C:/checkpoints/qwen35-08b C:/runs/q-fast-weight.json
python tools/measure_fast_weight_geometry.py C:/runs/q-fast-weight.npz C:/runs/q-geometry.json
python tools/qwen_memory_paths.py C:/checkpoints/qwen35-08b C:/runs/q-memory-paths.json
python tools/qwen_policy_memory_edit.py C:/checkpoints/qwen35-08b C:/runs/q-policy-state.json
python tools/qwen_policy_memory_edit.py C:/checkpoints/qwen35-08b C:/runs/q-policy-controls.json --controls-only
python tools/audit_prism_fast_weights.py C:/runs/prism_bridge.dll C:/prism-runtime C:/checkpoints/Ternary-Bonsai-2-9B-PTQ1_0.gguf C:/runs/q-bonsai-audit.json
python tools/probe_bonsai_memory.py C:/runs/prism_bridge.dll C:/prism-runtime C:/checkpoints/Qwen3.5-9B-Q4_K_M.gguf C:/runs/qwen-memory-edit.json C:/runs/q-qwen9-compare.json
python tools/fast_weight_capacity.py C:/runs/q-capacity.json
python tools/train_tiny_fast_weights.py C:/runs/q-train-tiny.json
```

The earlier head-discovery `qwen-memory-edit.json` is available as `qwen_screen` in the [previous experiment receipt](../../visuaml-client/voxel-replay/evidence/local-qwen-bonsai-memory-edit.json). The [Q-phase receipt](../../visuaml-client/voxel-replay/evidence/local-q-fast-weight-lab.json) records per-case measurements, checkpoint hashes and hashes of the saved raw operands. The raw Qwen and Prism arrays from this run remain in the local research data folder.
