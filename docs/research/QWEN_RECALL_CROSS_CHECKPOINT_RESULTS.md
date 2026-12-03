# The recall interaction transfers to Qwen3.5-2B Base

The [protocol](QWEN_RECALL_CROSS_CHECKPOINT_PROTOCOL.md) was committed at
`7c3f86e` before inference. It applies the 0.8B write footprint and reader
indices unchanged to the [official 2B Base checkpoint](https://huggingface.co/Qwen/Qwen3.5-2B-Base)
at snapshot `b1485b2fa6dfa1287294f269f5fb618e03d52d7c`. Both caches and
swapped activations are generated within the target model. All eight records
passed alignment, the tokenizer files had equal hashes, and both checkpoints
used identical query tokens. All sixteen self-swaps matched their baselines.

| Measure | Qwen3.5-0.8B Base | Qwen3.5-2B Base |
| --- | ---: | ---: |
| Direct question, joint swap median new-vs-old score change | +0.750 | +0.375 |
| Direct question, cases with positive joint change | 8/8 | 8/8 |
| Completion, joint swap median score change | −0.500 | −0.313 |
| Completion, cases with negative joint change | 8/8 | 8/8 |
| Direct question, median factorial interaction | +0.531 | +0.313 |
| Completion, median factorial interaction | +0.438 | +0.313 |
| Direct question, exact codes before → after joint swap | 0/8 → 5/8 | 1/8 → 2/8 |
| Completion, exact codes before → after joint swap | 6/8 → 3/8 | 0/8 → 0/8 |
| Corrected-text exact codes, direct question / completion | 0/8 / 8/8 | 5/8 / 8/8 |

The 2B query-only swap also moved the score in the predicted direction on all
eight records in both directions. Its adjacent-head joint control had median
effects of −0.063 for the direct question and +0.063 for completion. The
factorial interaction was positive on all sixteen 2B recipients. The one new
exact 2B answer under the joint swap was Belgium.

The follow-up replayed the same
[head-output decomposition](QWEN_RECALL_INTERACTION_RESULTS.md) in 2B. All
32 native arm readouts and eight reconstructed joint outputs reproduced the
2B transfer run. Adding just the head interaction to the baseline improved
the score in every direct question, with a median +0.313, compared with
+0.063 for the sum of the separate changes. Both of these isolated components
retained the single exact baseline answer. Belgium required their
combination. Adding the interaction on top of the additive output improved
the score in every case, with a median +0.313. The residual downstream
non-additivity on the additive path had median 0 and ranged from −0.188
to +0.063. This replicates the head-local attribution on this second
checkpoint and intervention path.

The directional effect replicated at the same head index even though the
0.8B write footprint retained zero exact field completions on 2B. The 2B
corrected-text control demonstrates the model can answer that task when given
the correct value in the prefix. This distinguishes transfer of the measured
reader interaction from transfer of effective memory editing. Both checkpoints
belong to the same model family, the cases are shared, and the exact scorer
requires immediate continuation with the two code tokens. Interventions use
answer-bearing caches and do not measure old-fact retention.

The [0.8B receipt](../../visuaml-client/voxel-replay/evidence/local-qwen-recall-fresh-cuda.json)
and [2B receipt](../../visuaml-client/voxel-replay/evidence/local-qwen2b-recall-transfer-cuda.json)
contain the per-case evidence. Reproduce on the exact local checkpoint in the
CUDA Torch and locked Transformers environment used in the preceding studies.
Run `tools/bench_qwen_recall_fresh.py <checkpoint> evidence/local-s-attention-code-edit.json <output> --device cuda --transfer-footprint`
from the replay directory.

The [2B decomposition receipt](../../visuaml-client/voxel-replay/evidence/local-qwen2b-recall-interaction-cuda.json)
is produced by `tools/bench_qwen_recall_interaction.py <checkpoint> evidence/local-s-attention-code-edit.json <2B transfer receipt> <output> --device cuda`.
