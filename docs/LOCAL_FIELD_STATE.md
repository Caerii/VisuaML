# Requested-field states and downstream routing in Qwen

[The attribute-routing study](LOCAL_ATTRIBUTE_ROUTING.md) showed that a linear readout from the final prompt token struggled with word-order reversals. Here the question is whether the information is easier to read at the requested field and whether intervening there moves a later routing decision.

## Position and layer controls

Each prompt names a fictional record, then asks for one field and explicitly rejects another. Pair members use the same words and exchange the requested and rejected values. The layouts put the requested field either first or last. Training, development, and test use disjoint field wordings. There are 24 training examples, eight for development, and 16 reversal test examples. Each group contains related prompts, and the groups should be treated as the unit for broader generalization.

For each role, the runner reads the hidden state of the final token in the field span. A third readout uses the final token of the whole prompt. The spans come from the fixture generator and are aligned to tokens with the Qwen tokenizer. The experiment gives the readout the role location and does not address how to find that location in ordinary prose. We fit the same ridge classifier at five depths and select its depth on the development split. We also report the final-depth-only scores.

The additional control holds the rejected field and its entire prefix fixed while changing the later requested field. This gives four pairs with identical rejected-token inputs and unequal expected classes. A deterministic readout of that causal prefix cannot distinguish the pair. The runner checks that the actual model states agree within numerical precision at every sampled depth. [Lean information-boundary proof](../visuaml-client/voxel-replay/proofs/DisjointEditRouting.lean)

## Live intervention

We replace one token's hidden state after an internal block with the state from its matched donor. The intervention layer is chosen on development data using the requested-field readout. The observation is the final-token classifier, fitted and frozen before the intervention. Two controls swap the rejected token or inject an equal-norm fixed-direction perturbation at the requested token. The locations and magnitudes of the rejected and requested swaps can differ. The equal-norm control matches magnitude and location but does not match the structure of a natural donor.

A donor switch counts only when the original recipient and donor had different final classifier decisions and the intervention moved the recipient to the donor's decision. Each intervention also checks that an earlier field state stays unchanged when the patched token comes later. Removing the hooks restores the unmodified final states bit for bit.

This establishes influence on the fitted downstream observer under a controlled interchange. It can include the lexical content of the source token. It does not establish where the backbone independently identifies grammatical roles.

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
python visuaml-client/voxel-replay/tools/evaluate_local_field_state.py --model-dir <cached-qwen-snapshot> --write
python visuaml-client/voxel-replay/tools/evaluate_local_field_state.py --model-dir <cached-qwen-snapshot> --reload
```

Use `--evidence <path>` for the 1.5B receipt.

[0.5B receipt](../visuaml-client/voxel-replay/evidence/local-field-state.json) · [1.5B receipt](../visuaml-client/voxel-replay/evidence/local-field-state-qwen-1.5b.json)

## Results

| Readout location | 0.5B reversals | 1.5B reversals | 0.5B fixed rejected prefix | 1.5B fixed rejected prefix |
| --- | ---: | ---: | ---: | ---: |
| Requested field | 16/16 | 14/16 | 8/8 | 7/8 |
| Rejected field | 12/16 | 10/16 | 4/8 | 4/8 |
| Final prompt token | 11/16 | 15/16 | 7/8 | 7/8 |

With the rejected field first and the prefix held fixed, its residual had a maximum difference of zero on both checkpoints at all sampled depths. The rejected-field readout hit the resulting 4/8 ceiling, while readouts after the requested field could exceed it. As a post hoc lexical control on the same split, a ridge classifier that saw just the requested span's word counts scored 12/16 on reversals and 6/8 on the fixed-prefix cases.

Both interventions selected the output of the first decoder block. The downstream observer used the final normalized residual from the last block, which can differ from the best development-selected observer in the table above.

| Patched token | 0.5B switches to donor | 1.5B switches to donor |
| --- | ---: | ---: |
| Requested field | 9/10 | 5/8 |
| Rejected field | 0/10 | 2/8 |
| Matched-norm sham at requested field | 0/10 | 0/8 |

The denominators count cases where the unmodified final classifier distinguished the donor from the recipient. The requested-token patch had the strongest downstream effect at both scales, although the most accurate observation point differed. No tested patch changed the earlier state, and both checkpoints restored the final residuals exactly.
