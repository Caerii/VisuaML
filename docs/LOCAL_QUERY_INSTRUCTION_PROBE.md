# An instruction probe for answering versus quoting

The [matched-suffix audit](LOCAL_QUERY_RELATIVE_ABLATION.md) showed that a topic router can edit a quotation because it contains the same text as a task request. This experiment trains a separate check for the requested operation. The edit requires both a recognized topic and permission from that check to answer the fragment.

## How the operation check learns

Each training pair has one task fragment and two prefixes. One asks for the missing continuation. The other asks to preserve the text without supplying a continuation. The two rows in a pair therefore use the same underlying task words. The probe takes the difference between the model's frozen residuals at the end of the two versions and fits one linear direction to those differences. A threshold at the mean training midpoint turns the resulting score into an answer-or-abstain decision.

The evaluated operation probe leaves out one entire task family during training. Training and test prefixes also differ, and the held-out fragments have different lexical items. The topic router still learns all three task labels. The comparison can therefore ask two separate questions. Can the answer-versus-quote direction transfer to an unseen task family? Can the topic router still choose the right edit when that direction allows it?

The word-baseline probe uses the same paired fitting rule on normalized word-presence vectors. Its vocabulary comes from the two training families and their prefixes. The topic-only router supplies a second control.

## Evaluation

Each held-out family contributes six fragments and two prefix pairs, for 12 pairs per family and 36 per model. A correct operation pair requires accepting the answer request and rejecting the quotation. A correct combined pair also requires choosing the intended topic edit on the answer request. The native audit installs the selected query edits on quoted prompts and measures full-vocabulary drift from the unedited model. These are paired intervention tests on handwritten instructions. They measure the behavior of the added router. They do not establish that the underlying model follows all quoting instructions.

## Results

| Model | Held-out task family | Topic only | Word-presence veto | Residual veto |
| --- | --- | ---: | ---: | ---: |
| GPT-2 | Names | 0/12 | 0/12 | 1/12 |
| GPT-2 | Capitals | 0/12 | 3/12 | 0/12 |
| GPT-2 | Opposites | 0/12 | 0/12 | 0/12 |
| Qwen | Names | 0/12 | 0/12 | 5/12 |
| Qwen | Capitals | 0/12 | 3/12 | 2/12 |
| Qwen | Opposites | 0/12 | 0/12 | 8/12 |

The table counts correctly routed matched pairs. The topic-only router edited all 36 quoted fragments in each model. The residual probe reduced those false edits to 29 in GPT-2 and seven in Qwen, while accepting 29 and 22 of the corresponding answer requests. The word-presence veto got three pairs right in each model and performed better than the residual veto on both capital holdouts.

Qwen's quoted names audit fell from 0.04224 to 0.00717 mean full-vocabulary KL with the residual veto. Its capital quotes stayed unchanged. In GPT-2, all quoted opposites still received an edit, and their KL was unchanged by the veto. The experiment shows limited transfer for one supervised direction in Qwen. It gives little evidence of comparable transfer in GPT-2. The two checkpoints and the two held-out wording pairs do not establish how instruction routing will behave on a broader prompt distribution.

## Reproduce locally

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
python visuaml-client/voxel-replay/tools/evaluate_local_query_instruction_probe.py --reload
```

[Held-out pairs and native measurements](../visuaml-client/voxel-replay/evidence/local-query-instruction-probe.json)

The [depth and position trace](LOCAL_QUERY_INSTRUCTION_DEPTH.md) separates a probe's ordering of answer and quote examples from its ability to transfer a fixed threshold.
