# When a circuit rewrite preserves learning

[The spectral composition study](SPECTRAL_COMPOSITION.md) measured how the alignment of residual directions changes local input fitting. Here the weights themselves learn. The experiment asks whether moving a trained circuit into a different hidden basis preserves the learning trajectory as well as its initial behavior.

## Transporting the update

A learned local expert has encoder `E` and readout `R`. For an invertible change of basis `G`, replacing them with `E' = G E` and `R' = R G⁻¹` preserves the effective matrix `R E`. For a differentiable loss that depends on the protected parameters through the unchanged computation, the chain rule transforms its gradients as follows.

```text
∇E' = G⁻ᵀ ∇E
∇R' = ∇R Gᵀ
```

To reproduce the original step, multiply the new encoder gradient by `G Gᵀ` on the left and the new readout gradient by `G⁻ᵀ G⁻¹` on the right. These multiplications recover exactly the updates `G ∇E` and `∇R G⁻¹` in exact arithmetic. This holds for a finite step, so iterating the steps preserves the trajectory with the same initialization, batches, and learning rates. An orthogonal basis change makes both correction matrices the identity. A scalar change of basis can demand reciprocal adjustments to the two layers, so one scalar multiplier on the whole update generally cannot recover the original dynamics.

The law also applies when the factors bracket a linear operation on a different tensor axis. In the attention experiment, the value projection changes channel basis and the output projection reverses the change. The softmax weights mix tokens independently of that value basis. Their query and key parameters can still learn.

## Local protocol

The expert study starts from the saved weights of the [18 independently trained switching networks](TRAINED_MOTIF_TRANSFER.md). Both experts from every checkpoint learn a fresh linear modification on fresh inputs. Each expert is tested with orthogonal, scaled, and anisotropic basis changes. The four arms use the original basis, ordinary gradient descent after the change, a scalar learning-rate correction, and the two-sided matrix correction. The scalar comparator gets the best least-squares match to the original first-order effective weight change on the training batch. The study measures output differences on held-out inputs at every step. The original and transported factors are compared directly as well.

The attention study embeds one expert from each checkpoint into a single-head nonlinear attention block. Query and key matrices are initialized independently and learned together with the value and output weights. It adapts on five-token input sequences and evaluates nine-token sequences never used for fitting. Targets come from a separately perturbed teacher. It tests whether matching the value and output updates also preserves query and key learning.

The protocol uses full-batch gradient descent, fixed basis changes, and no parameter-dependent regularization, momentum, or adaptive optimizer. The tests concern whether a rewrite preserves a learning rule. Ordinary gradient descent after a rewrite may converge faster or slower on a particular task.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
python visuaml-client/voxel-replay/tools/evaluate_learning_motif_transport.py --write
python visuaml-client/voxel-replay/tools/evaluate_learning_motif_transport.py --reload
```

[Learning traces and checkpoint provenance](../visuaml-client/voxel-replay/evidence/learning-motif-transport.json)

## Local results

The expert benchmark reproduced 108 paired cases. Ordinary gradient descent matched after orthogonal rewrites. After anisotropic rewrites, its median maximum difference on held-out outputs was 0.179. A scalar calibrated on the first training update reduced that gap to 0.114. The two-sided correction kept every trained factor within 1e-11 of the predicted transformed factor across all 16 steps.

All 18 softmax attention cases also matched across the corrected trajectory. The maximum held-out output difference was 3.8e-15, versus an ordinary-update median maximum difference of 0.110. The query and key weights changed during the test and matched between the native and corrected arms.

## A pretrained transformer check

The same principle was tested on CPU in the first attention layer of frozen-pretrained DistilGPT-2 (`2290a62682d06624634c1f46a6ad5be0f47f38aa`). Multiplying the value projection and its bias by 2 while dividing the attention output projection by 2 leaves the attention output unchanged. Three copies began from the same checkpoint: the original, the rescaled copy with ordinary SGD, and the rescaled copy with the value and output gradients multiplied by 4 and 1/4 respectively. Only those value and output parameters were trained, using the same two text prompts and four full-batch steps; two other prompts measured held-out logits. The rest of the model, including query and key, stayed fixed.

The initial held-out logits matched exactly in this CPU run. After four steps, the ordinary rescaled arm differed from the original by up to 0.3594 logits, while the transported arm's maximum difference was zero at the recorded precision. The ordinary rescaled arm's training loss decreased faster over the first three measured updates, illustrating that a changed trajectory is not automatically worse. This is a scalar reparameterization, a power-of-two scale, one layer and checkpoint, two short training and two held-out prompts, float32 arithmetic, and four SGD steps. It does not establish equality under arbitrary optimizers, regularization, mixed precision, or other model families. [Pretrained attention receipt](../visuaml-client/voxel-replay/evidence/local-distilgpt2-attention-gauge.json) · [Experiment](../visuaml-client/voxel-replay/tools/bench_real_attention_gauge.py)

A follow-up uses a different scale for each value channel, ranging linearly from 0.5 to 2, with reciprocal scaling of the corresponding output-projection rows. Alongside ordinary SGD and per-channel transport, a scalar comparator uses the single multiplier that best fits the desired transformed parameter update in least squares on the initial training batch; that multiplier is frozen thereafter. Initial held-out logits differed by at most 0.0000306 due to float32 arithmetic. After four steps, the maximum logit differences were 0.1126 for ordinary SGD, 0.0443 for the scalar comparator, and 0.0000306 with per-channel transport. The scalar is optimal only for that initial parameter-space least-squares objective, not for final loss or function-space similarity. The two prompts, layer, model, and optimizer are the same as the scalar experiment; the result is a numerical check, not a proof of universal behavior. [Uneven-scaling receipt](../visuaml-client/voxel-replay/evidence/local-distilgpt2-attention-anisotropic.json) · [Experiment](../visuaml-client/voxel-replay/tools/bench_real_attention_anisotropic.py)

A second follow-up tests Adam with the same uneven scaling. The transported arm maps each gradient into the original parameter coordinates, keeps Adam's first and second moments there, and maps the resulting update back. Its moments start at zero; this is not a migration of an already-trained optimizer's state. After four steps, the maximum held-out logit gap was 0.2802 with ordinary Adam in the new coordinates and 0.0000306 with the transported update, matching the initial float32 gap. A focused three-step float64 check compares the custom zero-weight-decay Adam update with `torch.optim.Adam` and separately checks the coordinate mapping. The model experiment uses fixed batches, no weight decay or dropout, one checkpoint and layer, and four steps; it does not test AdamW, non-diagonal bases, stochastic training, resumed optimizer states, or model quality. [Adam receipt](../visuaml-client/voxel-replay/evidence/local-distilgpt2-attention-adam-transport.json) · [Experiment](../visuaml-client/voxel-replay/tools/bench_real_attention_adam_transport.py)

For a mid-training check, the same model first takes two Adam steps, accumulating nonzero first and second moments. It is then copied and the attention rewrite is applied. The transported arm preserves the existing moments and step counter in original coordinates and maps subsequent gradients and updates; controls reset the optimizer, copy the moments without conversion, or rescale moments into the new coordinates but use ordinary Adam updates. Four steps after rewriting, maximum held-out logit gaps from the uninterrupted original were 0.0000382, 0.4637, 0.3315, and 0.3460 respectively. At the rewrite itself each gap was 0.0000382. Thus converting moments alone does not reproduce the original parameter update under this reparameterization. The experiment copies optimizer state in memory, not via checkpoint serialization, and does not test production resume, AdamW, or other model families. Lower trajectory divergence is not a claim of better loss or generalization. [Mid-training receipt](../visuaml-client/voxel-replay/evidence/local-distilgpt2-adam-migration.json) · [Experiment](../visuaml-client/voxel-replay/tools/bench_attention_adam_migration.py)

A separate-process local resume test writes the model weights, Adam moments, and step count to a temporary checkpoint after two warmup steps. A new Python process loads the file with `weights_only=True` and runs an unchanged restore, a rewritten attention layer with transported updates, and a rewritten layer with reset optimizer state. Over four further steps, the unchanged restore exactly matched the uninterrupted held-out logits; the transported arm stayed within 0.0000382 logits, while resetting the state reached 0.4637. The receipt hashes the temporary checkpoint, which is deleted after the test. This checks serialization and process restart on one machine with fixed batches and dropout disabled; it does not save random-number generator state, test crashes or multiworker recovery, validate arbitrary checkpoints, or demonstrate production resume. [Resume receipt](../visuaml-client/voxel-replay/evidence/local-distilgpt2-adam-resume.json) · [Experiment](../visuaml-client/voxel-replay/tools/bench_attention_adam_resume.py)

[The motif index](MOTIF_INDEX.md) stores these as finite learning traces scoped to full-batch gradient descent. A function-preserving rewrite can therefore carry evidence about which optimizer changes preserve its learning.
