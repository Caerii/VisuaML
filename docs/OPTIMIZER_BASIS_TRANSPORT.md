# Optimizer state across hidden-basis rewrites

[The gradient-descent study](LEARNING_MOTIF_TRANSPORT.md) showed that a function-preserving rewrite can require a correction to the next update. A stateful optimizer also remembers past updates. This experiment tests mid-training rewrites with PyTorch Adam and Nesterov momentum.

## What transfers

The rewrite replaces the two channel factors `E, R` with `G E, R G⁻¹`. If `g_E', g_R'` are gradients measured in this executable circuit, their source-coordinate values are `Gᵀ g_E', g_R' G⁻ᵀ`. Run the original optimizer on those pulled-back gradients and push the resulting parameters into the executable coordinates. This guarantees the same trajectory in exact arithmetic under a fixed correspondence. It does not require a full covariance matrix. It retains a source parameter copy and the original optimizer state. A later rewrite can change the executable basis again while retaining the same source state.

Adam also has a direct migration when the coordinate map is a permutation followed by independent nonzero scalings. For a scalar parameter mapped to `t θ`, permute the corresponding first and second moments, then divide them by `t` and `t²`. Keep their step count. The new per-coordinate epsilon is `ε/|t|` and its effective learning rate is `η |t|`. Those adjustments preserve the finite step even for a negative scale. The implementation covers standard Adam without decay, AMSGrad, or maximize mode.

## What the diagonal history cannot tell us

For a row of a coordinate transform that mixes two inputs with nonzero coefficients `a` and `b`, consider gradients with signs `(1, 1)` and `(1, -1)`. Their squares on the old axes are equal. In the new row the squares differ by `(a+b)² − (a−b)² = 4ab`. The executable witness uses two successive gradients in each history to also make the final first moments equal. Both source histories have identical Adam step counts, first moments, and diagonal second moments, and different rotated second moments.

This establishes the boundary for direct migration from only diagonal history, over unrestricted real gradient histories. Each transformed gradient coordinate must depend on at most one old coordinate. Invertibility then makes the map a permutation and scaling. Keeping the original coordinates gives the first method above. Storing additional cross-moment information would be another option. Lean checks the integer identity and the distinction when both coefficients are nonzero.

## Experiment

The source weights are the 18 [trained switching checkpoints](TRAINED_MOTIF_TRANSFER.md). Each contributes a linear expert and a softmax attention circuit. After seven warmup updates, a rewrite changes the hidden basis at the same time the learning target changes. Each case then runs 16 further updates on identical training batches. A second-rewrite arm changes to a new dense basis after eight continuation updates. Held-out inputs are scored after each update, including a sequence-length shift from five to nine tokens for attention.

The two ordinary baselines either copy the optimizer state into the new coordinates or reset it. The source-coordinate arm retains the warmup checkpoint. Direct diagonal migration runs only for a signed, scaled permutation. Initial outputs must match immediately before and after each rewrite.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
python visuaml-client/voxel-replay/tools/evaluate_optimizer_basis_transport.py --write
python visuaml-client/voxel-replay/tools/evaluate_optimizer_basis_transport.py --reload
lean +leanprover/lean4:v4.35.0 visuaml-client/voxel-replay/proofs/OptimizerBasisTransport.lean
```

[Replay receipts](../visuaml-client/voxel-replay/evidence/optimizer-basis-transport.json) · [Optimizer implementation](../visuaml-client/voxel-replay/tools/optimizer_basis_transport.py)

## Local results

| Optimizer | Cases | Copied-state median output gap | Reset-state median output gap | Original-state maximum gap across two rewrites |
| --- | ---: | ---: | ---: | ---: |
| Nesterov momentum | 72 | 0.318 | 0.329 | 6.6e-15 |
| Adam | 72 | 0.521 | 0.678 | 5.4e-15 |

Each case reports the largest absolute held-out output difference across the continuation. The two control columns take the median of those case-level gaps. All 36 direct Adam migrations across signed permutations and scalings matched within 2.0e-15. The experiments verify reproducibility of the original trajectory. They do not compare eventual task accuracy or the runtime of the optimizers.

[The motif index](MOTIF_INDEX.md) distinguishes the directly migratable diagonal state from the dense case, which keeps the optimizer in its source coordinates.

## AdamW and decoupled weight decay

The direct signed-permutation and scaling adapter now also supports a single AdamW parameter group with nonzero decoupled weight decay. If the rewritten parameter is `θ' = tθ`, the decay part of the source step maps exactly because `t(1 − ηλ)θ = (1 − ηλ)θ'`. The adaptive part still needs the per-coordinate learning-rate and epsilon corrections described above. In particular, applying the adjusted adaptive learning rate to weight decay too would change the decay and break this correspondence. The [implementation](../visuaml-client/voxel-replay/tools/optimizer_basis_transport.py) uses the original learning rate for decay. It rejects AMSGrad, maximize and differentiable mode; the basis and learning rate remain fixed, and every executable parameter must have a gradient.

A new seeded evaluation uses all 18 trained switching checkpoints, each as a linear expert and as part of a softmax attention circuit. Seven stock PyTorch AdamW warmup steps precede a basis rewrite and a target change; 16 updates follow. Both signed-permutation and dense bases are tested, with a second dense rewrite in one source-coordinate arm. Across 72 cases, the largest held-out output gap for retaining source coordinates was 4.89e-15, including two rewrites. Direct state migration was tested in the 36 signed-permutation cases and had maximum gap 2.22e-15. The copied-state and reset-state controls had median case-level maximum gaps 0.503 and 0.663, respectively. These are float64 trajectory comparisons, not measures of quality, training speed or generalization to full pretrained models. Each circuit uses simulated inputs and targets derived from perturbed factors; cases share the 18 original checkpoints.

An independent focused test compares migrated steps against stock PyTorch AdamW with unequal signed scales, nonzero epsilon, nonzero decay, four warmup steps and five different continuation batches. This checks parameter correspondence directly as well as output equality. The replay records input-archive and source hashes and library versions. It can be reproduced with:

```powershell
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
python -m unittest discover -s visuaml-client/voxel-replay/tools -p test_monomial_adamw.py
python visuaml-client/voxel-replay/tools/evaluate_adamw_basis_transport.py --reload
```

[AdamW replay receipt](../visuaml-client/voxel-replay/evidence/adamw-basis-transport.json)

### Pretrained grouped-query attention

The AdamW prediction was then checked on Qwen2.5-0.5B revision `060db6499f32faf8b98477b0a26969ef7d8b9987` on CPU in float32. After two stock AdamW warmup steps, the first attention layer's value channels and bias were scaled from 0.5 to 2, and the matching output-projection columns were inversely scaled. The 14 query heads share two value heads, so the output scaling repeats each value-head scale across its seven query heads. Only the value and output parameters learn; the rest of the pretrained model is fixed. The direct-migration arm uses an independently checked diagonal AdamW update specialized to these parameter shapes. A state-only control converts the existing moments but takes ordinary AdamW updates; a reset control discards the warmup moments.

The largest held-out logit difference was 0.0000181 immediately after the rewrite. After three further updates it was 0.0000305 for direct migration, 0.2404 for state-only, and 1.3680 for reset. The migrated parameter values were within 8.95e-8 of their predicted transformed values. All arms used the same two short training prompts and two held-out prompts. These numbers measure trajectory similarity, not generalization or model quality; one layer, checkpoint, seedless fixed workload, dtype, and optimizer configuration do not establish a general pretrained-model result. The control arms can have different training losses, and divergence from the native trajectory is not itself worse task performance. Dropout, resumed processes, distributed training, mixed precision, schedules, and long-term behavior were not tested.

The [experiment](../visuaml-client/voxel-replay/tools/bench_qwen_gqa_adamw_migration.py) and [receipt](../visuaml-client/voxel-replay/evidence/local-qwen25-gqa-adamw-migration.json) record the model revision, prompts, optimizer settings and traces. A same-machine [repeat](../visuaml-client/voxel-replay/evidence/local-qwen25-gqa-adamw-migration-repeat.json) produced identical recorded traces; it is not an independent workload or machine. A focused float64 test checks the specialized migration against stock PyTorch AdamW after nonzero warmup, including a negative scale.

### Pretrained recurrent-memory readout

The same optimizer transport was tested at the normalization-to-output-projection boundary *after* the first recurrent-memory read in Qwen3.5-0.8B Base revision `dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68`. After two stock AdamW warmup steps, a different scale from 0.5 to 2 was applied to each of 128 normalization channels, with the inverse applied to the corresponding output-projection columns across all 16 value heads. Only those normalization and output-projection parameters were trained; the recurrent update was unchanged. Three subsequent steps used the same two training prompts. Two other prompts supplied held-out logits.

The initial maximum logit difference was 0.0000105. After three updates the direct-migration, moment-only and reset gaps were 0.0000131, 0.6644 and 0.9517 respectively. The migrated parameter gap from the expected scaled native parameters was at most 4.77e-7 at the end. The transported path uses the independently tested diagonal adapter from the grouped-query experiment. A same-machine repeat produced an identical receipt; it is not an independent workload or machine. These are float32 CPU runs on the PyTorch fallback, with one layer and checkpoint, a small fixed workload, and no dropout. They do not test learning inside the recurrent memory, model quality, other seeds or architectures, mixed precision, distributed training, or a model used for deployment. [Experiment](../visuaml-client/voxel-replay/tools/bench_qwen35_readout_adamw_migration.py) · [Receipt](../visuaml-client/voxel-replay/evidence/local-qwen35-readout-adamw-migration.json) · [Repeat](../visuaml-client/voxel-replay/evidence/local-qwen35-readout-adamw-migration-repeat.json)
