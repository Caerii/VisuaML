# Sequential residual edits on a local pretrained transformer

The controlled [motif experiments](OBSERVABLE_INTERVENTION_TRANSFER.md) measured behavior on small switching networks. This experiment runs a pretrained Qwen2.5-0.5B checkpoint already cached on the machine. It uses the Hugging Face weight snapshot so the test can read and edit a hidden tensor directly. It does not require a running inference server and does not rewrite the cached files.

## What changes

The frozen transformer produces a residual vector at the final token of each prompt. A rank-one adapter adds a direction to that vector, with a strength computed from the prompt itself. The experiment adds three adapters in order, one for each fictional stockroom association. Each sees three fitting templates for its own association. It uses fixed generic distractor words, so the direction of an earlier adapter does not use later task labels.

The protected arm constrains a new adapter's strength to zero on the prior tasks' fitting prompts and four unrelated calibration prompts. The unconstrained arm uses the same rank and only the current task's prompts. Both arms evaluate four held-out templates per association and eight untouched anchor prompts. The anchors measure top-token changes and the KL divergence from the original next-token distribution.

Intermediate stages are scored from the recorded final residual and the model's linear output projection. Each complete bank is also executed in a real hook on the final normalization module, and the live logits are checked against the cached prediction. Removing the hooks and repeating the forward pass must give the original logits bit for bit. These are reversible additive edits to a frozen model. The study tests a narrow form of retaining associations through sequential augmentation.

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
python visuaml-client/voxel-replay/tools/evaluate_local_residual_learning.py --model-dir <cached-qwen-snapshot> --write
python visuaml-client/voxel-replay/tools/evaluate_local_residual_learning.py --model-dir <cached-qwen-snapshot> --reload
```

## Local results

| Final bank | Earlier fitting prompts | All fitting prompts | Held-out templates | Anchor top-token changes | Mean anchor KL |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unconstrained | 0/6 | 3/9 | 5/12 | 8/8 | 3.311 |
| Protected | 5/6 | 7/9 | 5/12 | 5/8 | 1.733 |

The protected update preserved the old fitting prompts much better and reduced anchor drift. Both banks still answered only five of the 12 held-out templates, and their correct templates differed. The anchors were unrelated to the tasks and were never used in fitting. The two live hooks matched the linear prediction to below 2.4e-5 across the measured logits. Removing the hook restored the baseline bit for bit.

The result favors protection on the prompts used to define it. It gives no evidence of improved aggregate generalization to new phrasings. A more selective way to activate an edit should be tested on held-out paraphrases and unrelated prompts before growing the bank.

[Checkpoint hash, prompts, and measured outcomes](../visuaml-client/voxel-replay/evidence/local-residual-learning.json)
