# Keeping sequential edits local on a pretrained model

In the [first local Qwen experiment](LOCAL_RESIDUAL_LEARNING.md), a projection kept new edits from disturbing prior fitting examples. It still changed predictions on unrelated prompts. This experiment tests whether a new association can be attached to a discrete route while the model weights stay frozen.

## What is learned

The sequence adds six fictional associations involving three entities. Each entity has two different answers, one for inventory and one for tree cultivation. There are three fitting templates and five held-out phrasings per association. The same names appear in unrelated and near-scope prompts, where applying an edit is undesirable. There are also multi-name and unrelated anchor controls.

The classifier sees the final Qwen residual of each prompt after its registered entity name is replaced with a shared placeholder. It chooses the context of the nearest prototype by cosine similarity. Its reference set contains three inventory, three cultivation, and six other templates. These templates define context independently of the answer values. The name itself is matched literally using a fixed roster shared by both routed baselines. When a prompt has multiple registered names, the routed methods abstain.

The scope-calibrated variant gets eight extra negative templates with context cues but a different question. For each class it sets a minimum margin to the largest lead over the second class on misrouted negatives from that calibration set. No test prompt determines the threshold. Separate near-scope test prompts share topical words with the supported domains while asking for other attributes.

All arms use the same output edit direction for a given association. The protected linear baseline fits a new direction's activation key against its own training prompts and earlier fitting examples. The name-only arm applies the edit based on the name alone, so two facts about the same name can both activate. The context arms apply an edit only for their assigned name and scope.

## What the locality rule guarantees

A frozen routing function selects at most one pair of name and scope. Inserting a different key cannot change the edit returned on a previously selected key. Distinct insertions also commute. Lean checks both statements. This is a property of the bank for a fixed router. Whether a fresh prompt lands in the right route remains an empirical question, including abstention under distribution shift.

The runner recomputes residual activations with an actual hook at the final normalization of the cached Qwen2.5-0.5B model. Both context arms must reproduce the cached prediction from the live hook. Removing the hook must restore the original residuals bit for bit. The scope gate uses a separate forward on the anonymous prompt. This test measures behavior and does not benchmark serving overhead.

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
python visuaml-client/voxel-replay/tools/evaluate_local_context_gated_edits.py --model-dir <cached-qwen-snapshot> --write
python visuaml-client/voxel-replay/tools/evaluate_local_context_gated_edits.py --model-dir <cached-qwen-snapshot> --reload
lean +leanprover/lean4:v4.35.0 visuaml-client/voxel-replay/proofs/DisjointEditRouting.lean
```

[Measured edits and context predictions](../visuaml-client/voxel-replay/evidence/local-context-gated-edits.json) · [Lean lookup proof](../visuaml-client/voxel-replay/proofs/DisjointEditRouting.lean)

## Local results after all six edits

| Method | Correct association prompts | Changed top token on same-name negatives | Changed top token on near-scope negatives | Changed top token on unrelated anchors |
| --- | ---: | ---: | ---: | ---: |
| Protected linear key | 11/30 | 8/15 | 12/15 | 6/8 |
| Literal name only | 12/30 | 15/15 | 15/15 | 0/8 |
| Name and learned context | 30/30 | 3/15 | 6/15 | 0/8 |
| Calibrated abstention | 24/30 | 3/15 | 3/15 | 0/8 |

The 30 association prompts are ten distinct templates crossed with the three registered names. Each negative set contains five distinct templates crossed with those names. The context classifier anonymizes names, so decisions for a template should be treated as related across entities. The calibrated gate rejected one additional near-scope template and missed two supported templates. It kept the same generic false positive. Neither context arm changed the three multi-name controls, and removing the hook restored the recorded residuals exactly.

The result supports scoped lookup as a way to prevent interference between installed edits. It exposes a separate problem in the classifier. Closely related or unfamiliar prompts can still land in the wrong scope. Raising the confidence threshold alone reduced coverage without eliminating that routing error.
