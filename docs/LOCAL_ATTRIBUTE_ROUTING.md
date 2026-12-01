# Does the edit router recognize the question being asked?

[The previous Qwen study](LOCAL_CONTEXT_GATED_EDITS.md) made edits independent once a name and scope were selected. It still misrouted prompts that shared topical words with a supported question. This experiment holds the topic and name fixed and changes the requested field.

## What the experiment compares

All routers see the same 16 labeled source prompts. The bag-of-words baseline counts tokens, ignoring their order. The nearest-activation baseline uses cosine similarity in the final frozen Qwen residual. One ridge classifier fits these residuals to the three classes. A second ridge classifier also fits the differences within two source pairs. The added loss asks that a change in the requested field move the routing score toward the edit class and away from abstention. The same coefficient is used for both Qwen checkpoints, and no test prompt determines it.

The test contains four pairs that reverse the requested and rejected fields without changing the word counts. It also contains eight indirect paraphrases, including requests for attributes we did not install. The exact scoring unit is an anonymous template. The model-edit replay crosses each of the 16 test templates with the three registered names. This produces 48 dependent cases. The entity spelling identifies the entry and the router chooses whether its attribute is requested.

Lean checks the information boundary behind the word-count control. Whenever two prompts have the same feature vector and disagree in their target label, any deterministic classifier restricted to those features must err on at least one of them. This guarantee applies to the constructed reversal pairs and does not give a lower bound for a router that sees token order.

## Live intervention and scope

The matched classifier reads only a small subspace of the final residual. On each held-out reversal, the benchmark replaces those coordinates with the donor prompt's coordinates. An equal-norm sham perturbs an orthogonal direction. This tests whether those coordinates carry the decision of the fitted router. It does not locate the upstream Qwen computation that produced them.

The model then executes an actual output edit at the final normalization for the selected name and scope. The replay checks this against the cached computation and removes the hook to verify restoration. Routing mistakes and missed edits are included in the result. The answers are single-token fictional associations, and the underlying weights are frozen.

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
python visuaml-client/voxel-replay/tools/evaluate_local_attribute_router.py --model-dir <cached-qwen-snapshot> --write
python visuaml-client/voxel-replay/tools/evaluate_local_attribute_router.py --model-dir <cached-qwen-snapshot> --reload
lean +leanprover/lean4:v4.35.0 visuaml-client/voxel-replay/proofs/DisjointEditRouting.lean
```

The two checkpoints use separate receipts. Pass `--evidence <path>` when running the 1.5B checkpoint or another model.

[Qwen 0.5B receipt](../visuaml-client/voxel-replay/evidence/local-attribute-router.json) · [Qwen 1.5B receipt](../visuaml-client/voxel-replay/evidence/local-attribute-router-qwen-1.5b.json)

## Reading the result

Word counts tied the two alternatives in every reversal pair, as designed. On the 0.5B model, the matched-difference router got both sides right on one of four pairs. Its two-dimensional intervention reproduced all eight donor decisions and changed two of the original decisions. The orthogonal sham changed none. The remaining pairs illustrate a limit of interchange testing. Transplanting the fitted readout signal cannot supply a distinction that this router never made.

| Router | 0.5B reversal | 0.5B indirect | 1.5B reversal | 1.5B indirect |
| --- | ---: | ---: | ---: | ---: |
| Bag of words | 4/8 | 5/8 | 4/8 | 5/8 |
| Nearest activation | 4/8 | 4/8 | 4/8 | 5/8 |
| Ridge on labels only | 3/8 | 7/8 | 5/8 | 4/8 |
| Ridge with matched differences | 5/8 | 7/8 | 4/8 | 4/8 |

The same paired training change helped the smaller checkpoint on reversals and hurt the larger one. The paired routers agreed on seven of the 16 anonymous test decisions. Both got both sides right on one of four reversal pairs. On the larger model the same two-direction interchange reproduced eight donor decisions, changed two decisions, and had no decision changes under the sham.

In the live named replay, the smaller paired router got 12 of 24 positive prompts right and changed none of the 24 negative prompts. The larger one got 13 positive prompts right and applied edits on 15 negatives, changing every corresponding top token. Parameter count did not make this fitted router more reliable. Both runs restored the recorded residual tensors bit for bit.

All five false-positive templates on the 1.5B checkpoint selected the orchard route. Two were stockroom questions. The error therefore includes routing across the top-level context boundary, alongside confusion between requested fields. The low intervention rank follows from the three mutually exclusive outputs and the centered fitting targets. It describes the fitted readout's dependence on the residual, without bounding the dimension of the upstream model state.
