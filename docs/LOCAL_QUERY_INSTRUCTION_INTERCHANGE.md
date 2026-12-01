# Does an instruction activation affect a later readout?

The [position control](LOCAL_QUERY_INSTRUCTION_POSITION.md) found a readable answer-versus-quote signal at some positions. A readable signal could be incidental. This experiment replaces one activation in the actual model and measures whether the later fragment readout moves toward the donor prompt.

## The intervention

A pair contains the same task fragment after two different instructions. One asks for an answer. The other asks for a quote. At a chosen block entrance, exchange the residual vector of one token between the two prompts. Do this in both directions, keeping the rest of each receiver prompt intact. Every swap site has the same token ID in both prompts, and its absolute position is aligned to 48. The two sites are aligned in separate runs.

The intervention targets either the instruction delimiter or the last token of the fragment. It runs at the embedding layer and at two later block entrances. The layer-zero swap is an exact no-op control because those site embeddings already match. For the later instruction swaps, a random control adds a perturbation at the same site with the same Euclidean norm as the real activation difference.

The final-block fragment readout uses a linear probe trained on the other two task families in the same alignment condition. The probe is fixed while the model runs the swaps. We measure movement along the difference between the receiver's original score and the clean donor score. A coefficient of one would reproduce that difference exactly. Zero means the changes had no net component in the donor direction. The coefficient pools the two swap directions with a least-squares fit through zero.

## Results

Each range spans the three held-out task families. Positive coefficients indicate movement toward the donor score. Negative coefficients indicate movement in the opposite direction.

| Model | Block | Swapped site | Donor movement coefficient |
| --- | ---: | --- | ---: |
| GPT-2 | 3 | Instruction delimiter | −0.226 to −0.067 |
| GPT-2 | 9 | Instruction delimiter | +0.008 to +0.110 |
| GPT-2 | 3 | Fragment end | −0.202 to +0.199 |
| GPT-2 | 9 | Fragment end | +0.449 to +0.964 |
| Qwen | 6 | Instruction delimiter | −0.045 to +0.005 |
| Qwen | 18 | Instruction delimiter | −0.009 to −0.001 |
| Qwen | 6 | Fragment end | −0.003 to +0.061 |
| Qwen | 18 | Fragment end | +0.793 to +0.952 |

All embedding-layer swaps left the readout bit-identical. The random delimiter perturbations had coefficients between −0.037 and +0.041 in GPT-2 and between −0.022 and +0.001 in Qwen. The real delimiter swap did sometimes affect the later readout. At GPT-2 block 3 it moved the score away from the donor in all three families. Neither model exhibited reliable donor transfer through the tested delimiter swaps.

The late fragment swaps were much more consistent. They reversed the clean within-pair score order on 27 of 36 pairs in GPT-2 and 34 of 36 in Qwen. This establishes causal leverage over the later probe score at the tested late fragment sites. The earlier instruction information may reach the fragment through other tokens, through multiple paths, or at depths between the sampled blocks.

## Scope

This is an intervention on one residual vector of a frozen model. A change in the later probe score establishes a causal path from the patched activation to that score under the tested setup. The swap moves all components of the residual, and the experiment does not localize a particular head or show that the model's generated answer would change. The two sites use different whole-prompt absolute alignment frames in GPT-2.

## Reproduce locally

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
python visuaml-client/voxel-replay/tools/evaluate_local_query_instruction_interchange.py --reload
```

[Both swap directions, held-out families, and controls](../visuaml-client/voxel-replay/evidence/local-query-instruction-interchange.json)

The [native-output audit](LOCAL_QUERY_INSTRUCTION_OUTPUT.md) measures the same late swap's effect on the checkpoint's first next-token distribution.
