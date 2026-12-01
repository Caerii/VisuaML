# Do instruction activation swaps change the model's next token?

The [interchange experiment](LOCAL_QUERY_INSTRUCTION_INTERCHANGE.md) changed a later answer-versus-quote probe score by swapping the fragment-end activation. This follow-up measures the model's own output distribution and greedy next token after the same kind of intervention.

## Native output audit

Each held-out pair has the same task fragment under answer and quote instructions. The final fragment token has the same identity and absolute position in both prompts. At an early or late block entrance, swap its residual between the paired prompts in both directions. A late random control uses the same perturbation size as the late swap. The layer-zero swap must leave the output exactly unchanged.

For each condition the actual frozen model runs through the final normalization. The experiment projects that state against the checkpoint's full output vocabulary in float64 and measures:

- Distance to the clean donor distribution using forward KL. The reported fraction of distance closed uses the sum of donor-to-receiver KL before and after the intervention.
- Changes in the greedy next token. In cases where the clean pair's top tokens differ, the audit counts whether the edited receiver takes the donor's top token.
- Changes in the intended task answer's logit margin over the matched alternative. The same two candidates are tracked in both prompt versions.

The donor can itself answer a quoted prompt or choose an unrelated continuation. Movement toward its distribution is evidence of a causal change in native output. It does not establish whether either prompt was followed correctly. The audit scores the first next token only.

## Results

| Model | Held-out task | Donor KL gap closed by late swap | Donor top token matched when clean tokens differed |
| --- | --- | ---: | ---: |
| GPT-2 | Names | 53.7% | 0 eligible |
| GPT-2 | Capitals | 39.7% | 7/14 |
| GPT-2 | Opposites | 50.1% | 2/4 |
| Qwen | Names | 76.8% | 0 eligible |
| Qwen | Capitals | 96.7% | 4/4 |
| Qwen | Opposites | 93.1% | 12/14 |

The late swap reduced donor KL on 60 of 72 receiver runs in GPT-2 and 71 of 72 in Qwen. The late random control increased mean donor KL in every task family. Early swaps increased it in all three GPT-2 families and closed only 0.5% to 13.4% of the gap in Qwen. All embedding shams left the native distribution bit-identical.

Late swaps made the greedy next token match the donor in 9/18 clean disagreements in GPT-2 and 16/18 in Qwen. The names pairs never disagreed on the clean top token, but swapping still moved their full distributions. This is why neither a probe score nor the top token alone captures the effect. The clean intended-answer margin was positive on average even for the quote prompts in every family. The observed donor transfer cannot be equated with obeying the quotation instruction.

## Reproduce locally

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
python visuaml-client/voxel-replay/tools/evaluate_local_query_instruction_output.py --reload
```

[Native output, margin, and greedy token measurements](../visuaml-client/voxel-replay/evidence/local-query-instruction-output.json)

The [subspace experiment](LOCAL_QUERY_INSTRUCTION_SUBSPACE.md) measures how much native output transfer survives after restricting the activation swap to one or four learned directions.
