# Can attention sensitivity guide a learned query edit?

The [moving-query study](LOCAL_GPT2_QUERY_MOMENTS.md) found that the local response of a head is the attention-weighted covariance of its keys and values. A key that the query favors can increase or decrease the output depending on the value paired with it. This study asks whether that local calculation helps choose where to learn.

## The learning problem

GPT-2 sees a sentence that introduces two people, repeats one of their names as the giver, and ends just before the recipient's name. The two-name margin is the logit of the intended recipient minus the logit of the other person. The score is a comparison between these two names. It does not evaluate the full next-token ranking.

The train and test splits each contain 48 prompts. They use different name pairs and sentence templates. For each template and pair, the experiment swaps name order and which person is repeated. Each policy learns a single vector added to the last token's query in the final attention block. The same edit is applied to every prompt, without an activation rule. Keys, values, and pretrained weights remain frozen. The model runs the actual final attention, output projection, MLP, and final normalization after the edit.

## Where the update can move

For each training prompt, differentiate its name margin with respect to all 768 query coordinates. This derivative combines the key/value covariance with the remaining network's sensitivity to attention output. The runner independently checks that contraction against differentiation through dense softmax.

The top eight right singular vectors of the stacked derivatives define the task-sensitive subspace. If a direction affects many training margins, it contributes to this spectrum even if some prompts' gradients point in opposite directions. The subspace is selected from the training prompts alone. Test derivatives are computed only to assess the local forecast after fitting.

Each fitted arm gets 28 updates at each tested query norm budget. The controls use three seeded random eight-dimensional subspaces, and an unrestricted update over all query coordinates. A further arm optimizes the linear forecast inside the same task-sensitive subspace. The finite fitting arms use the actual response to the changed attention weights. They replay the last readout from cached keys, values, and residuals, then compute the true output loss of that block. Final metrics are checked with an independent hook in the complete pretrained forward pass.

The unrelated-token audit measures RMS movement in 16 other logits on the same prompts. It measures collateral movement on those outputs. Preservation of unrelated tasks would require a separate experiment.

## Results

The eight selected directions captured 94.1% of the squared singular values of the training margin Jacobian. The baseline correctly chose the recipient on all 48 test prompts and had a mean two-name logistic loss of 0.03102. Every fitted arm retained 48 correct choices. The loss changes below show changes in the score margin on examples the model could already resolve.

| Query norm budget | Eight selected directions, finite fit | Eight selected directions, tangent fit | Best of three random subspaces | All 768 coordinates |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 0.01869 | 0.01822 | 0.02787 | 0.01736 |
| 8 | 0.01040 | 0.01006 | 0.02319 | 0.00344 |
| 24 | 0.00513 | 0.00600 | 0.01692 | 0.00036 |

The task-sensitive subspace improved on every seeded random subspace at the same norm. Fitting all coordinates improved more at every budget. The linear policy was competitive inside the selected subspace, even though its forecasts of individual margins weakened as norms increased. For the finite fit in that subspace, the test margin forecast error rose from 0.19 logits RMS at norm 2 to 8.93 at norm 24. A subspace that captures most local sensitivity can still miss useful finite-update directions.

There was a cost on the same prompts. The finite fit within the eight-dimensional subspace moved the audited logits by 0.55, 1.61, and 4.99 logits RMS as the budget increased. The unrestricted fit moved them by 0.90, 3.70, and 4.60 logits RMS. The smaller subspace reduced collateral movement at the two smaller budgets. It did not enforce preservation. The comparison covers a frozen GPT-2 block and one narrow prompt family, with 12 test quartets across six held-out name pairs.

The cached finite readout matched every full-forward name margin within 4.2e-6 logits in both splits. The receipt records each fit's 28 pre-update losses and its final live-hook evaluation.

## Reproduce locally

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
python visuaml-client/voxel-replay/tools/evaluate_local_gpt2_query_learning.py --reload
```

[Raw learning traces and results](../visuaml-client/voxel-replay/evidence/local-gpt2-query-learning.json)

The [query protection experiment](LOCAL_GPT2_QUERY_PROTECTION.md) tests whether fitting the same query update can preserve the full prediction distribution on separate unrelated prompts.
