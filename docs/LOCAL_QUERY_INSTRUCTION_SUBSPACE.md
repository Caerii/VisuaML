# How much of the instruction swap fits in four directions?

The [native-output audit](LOCAL_QUERY_INSTRUCTION_OUTPUT.md) found that swapping the entire late fragment residual pulled next-token predictions toward the clean donor in GPT-2 and Qwen. A full swap moves every component of that vector. This experiment asks how much of the output effect remains if the swap is restricted to a small set of directions learned from matched answer and quote prompts.

## The decomposition

For each training pair, subtract the quote residual from the answer residual, normalize the difference, and stack the rows. Leave out the evaluated task family entirely. The first one or four right singular vectors of that matrix define the tested subspaces. The held-out prompts use new instruction wording and new items.

For a receiver-to-donor difference `d` and orthonormal basis `U`, the four-direction edit is `U Uᵀd`. The remaining edit is `d − U Uᵀd`. Their squared lengths sum to the squared length of the full difference. The runner checks this identity and orthogonality on the held-out examples. It also tests a random perturbation of the same length as each four-direction edit.

The two components add in activation space. The downstream logit margins need not add because the rest of the model is nonlinear. The experiment measures the finite interaction by subtracting both component effects from the full effect.

## Evaluation

The matched fragments, alignment, late blocks, and output measurements are inherited from the native-output audit. The full swap must reproduce the earlier results exactly. Each arm is a live forward pass of the frozen checkpoint. The measured outcomes include movement toward the donor's full next-token distribution, the greedy next token, and the intended answer's margin over its matched alternative.

The fitted directions can capture effects of the training instructions besides the requested operation. Strong performance would show how much the intervention transfers through those directions on this test. It would not establish a complete instruction representation or compliance with the prompt over a generated response.

## Results

The last four columns give the percentage of the original donor KL gap closed. Negative values indicate movement away from the clean donor.

| Model | Task | Donor activation energy in four directions | Full swap | One direction | Four directions | Orthogonal remainder |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| GPT-2 | Names | 3.4% | 53.7% | 1.9% | −0.7% | 57.6% |
| GPT-2 | Capitals | 3.0% | 39.7% | −2.1% | 3.7% | 38.1% |
| GPT-2 | Opposites | 1.8% | 50.1% | −0.7% | 1.3% | 49.9% |
| Qwen | Names | 21.4% | 76.8% | 15.7% | 24.4% | 41.1% |
| Qwen | Capitals | 28.7% | 96.7% | 56.8% | 66.4% | 56.6% |
| Qwen | Opposites | 27.6% | 93.1% | 66.0% | 71.4% | 50.1% |

Qwen's four-direction swap matched the donor's top token in 10 of the 14 clean opposites disagreements, versus 12 for the full swap. It did not match the donor's top token in any of the four capitals disagreements despite closing most of that family's KL gap. The matched-norm random control closed no gap in any Qwen family. The GPT-2 decomposition left nearly all of the measured effect in the orthogonal remainder.

The two component effects on the intended-answer margin missed the full effect by 0.018–0.164 logits RMS across the six comparisons. The corresponding full effects ranged from 0.59 to 1.65 logits RMS. The decomposition in activation space is exact in real arithmetic. The downstream margins include a measurable interaction, and KL is itself nonlinear. These results compare one fitted subspace per held-out family in two checkpoints.

## Reproduce locally

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
python visuaml-client/voxel-replay/tools/evaluate_local_query_instruction_subspace.py --reload
```

[Activation energy, native output and finite interaction results](../visuaml-client/voxel-replay/evidence/local-query-instruction-subspace.json)

The [output-aware follow-up](LOCAL_QUERY_OUTPUT_SUBSPACE.md) chooses four directions by their predicted effect on next-token probabilities and compares them at matched perturbation size.
