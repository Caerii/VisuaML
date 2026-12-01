# Learning an edit without a donor or a new backward pass

The [prompt-specific gradient study](LOCAL_BINDING_GRADIENTS.md) found one activation direction per prompt that could reverse a two-name preference. Finding that direction used the target score's backward pass. This study asks whether VisuaML can learn an inexpensive approximation on earlier prompts and reuse it on new names and phrasings.

## What the learned correction does

The target is still the logit difference between two candidate names. We start with the difference between their vocabulary output weights. As a geometry-aware baseline, we apply the derivative of the model's final normalization to that difference, evaluated at the current last-token activation. This uses the measured state and the original layer weights. The derivative has a closed form for GPT-2's LayerNorm and Qwen's RMSNorm, so the baseline needs no gradient calculation through the remaining decoder blocks. [LayerNorm](https://arxiv.org/abs/1607.06450) · [RMSNorm](https://proceedings.neurips.cc/paper_files/paper/2019/hash/1e8a19426224ca89e83cef47f1e7f53b-Abstract.html)

The true gradient also reflects the intervening attention and feed-forward computation. We measure it on the training prompts, normalize it, and fit a ridge-regression correction to the normalization-only baseline. We retain a rank-16 approximation of the learned correction. One fit uses only the training name pairs. A second fit adds four auxiliary word pairs per prompt, drawn from a fixed list of ordinary nouns, to test whether additional output directions help the correction transfer. The regularization value is selected by actual intervention results on the separate development prompts.

The normalization derivative scales the output direction and compensates for how an edit changes the state's own scale. In LayerNorm it also removes its mean. Independent autograd comparisons on small inputs agreed with the closed form within `6.7e-16` for LayerNorm and `3.4e-7` for the tested RMSNorm implementation, which uses float32 internally.

## What is available on a held-out prompt

A new prompt supplies its last-token activation and the two candidate token IDs. The desired name is specified by the experiment. The edit points toward that name, and all methods get the same norm budget on the same prompt. Its scale relative to the clean activation norm is fit on training data. The held-out edit uses no donor state. The learned method applies a rank-16 correction and skips the suffix backward pass. A separate true-gradient arm uses a new backward pass as a live control at the same norm.

We also test edits that first project away estimated gradients for a fixed list of unrelated output words. We apply that guard to both the normalization-only and learned methods to compare which gradient estimates help. The measured collateral quantity is the RMS change of those logits after subtracting their mean change. This tracks relative scores on the selected anchors. Generated continuations and full-vocabulary effects are outside the measurement.

The models and blocks are the same pinned GPT-2 small and Qwen2.5-0.5B snapshots and intervention boundaries as the previous study. Training, development, and testing use different names and phrasings, with 48 test prompts per model. The original donor-free learned edits are independently executed through the full model. A clean replay after hook removal verifies restoration.

The initial run saturated the Qwen reversal count. We added a half-budget replay of the same test prompts to see how the methods behave when the intervention is smaller. That comparison is exploratory because it was added after seeing the first results.

## Local results

Each entry gives the number of reversals out of 48. The full budget was 22.9% of the clean activation norm for GPT-2 and 14.3% for Qwen, as estimated from training. Every method uses that same prompt-specific budget in its corresponding column.

| Method | GPT-2 full | GPT-2 half | Qwen full | Qwen half |
| --- | ---: | ---: | ---: | ---: |
| Raw output weights | 42 | 6 | 48 | 12 |
| Normalization only | 44 | 7 | 48 | 11 |
| Learned correction from 48 name gradients | 43 | 13 | 48 | 13 |
| Learned correction from 240 gradients | 44 | 13 | 48 | 14 |
| Normalization only with anchor guard | 42 | 7 | 48 | 11 |
| Learned correction with anchor guard | 45 | 12 | 48 | 14 |
| Actual suffix gradient | 48 | 42 | 48 | 35 |

The fitted correction increased the average shift toward the desired name at full budget. It matched the normalization-only reversal count in both models. At half budget it improved reversal counts on the same prompts, with a substantial gap to the true gradient. The auxiliary readouts added one reversal in Qwen and gave the same count in GPT-2 as training on names alone.

In Qwen at full budget, the learned guard reduced mean anchor RMS from 0.411 to 0.309 logit units, with all 48 reversals preserved. The normalization-only guard was close at 0.312. On GPT-2 the learned guard reduced collateral relative to the unguarded learned edit, but changed the anchors more than the guarded normalization baseline (0.321 versus 0.280) while reversing three more prompts. The trade-off depends on the model and which baseline is used.

The warm 12-prompt benchmark took 0.43 ms and 1.23 ms to select an unguarded learned direction, versus 260 ms and 294 ms to calculate the exact suffix gradient on this CPU. This comparison excludes fitting the correction, choosing the protected directions, capturing the prefix, and replaying the edit. The full-budget learned edits matched their full-hook scores bit for bit in both models. The repeated full-budget comparison reproduced all of its original scores.

## Reproduction

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
python visuaml-client/voxel-replay/tools/evaluate_local_binding_adjoint.py --write
python visuaml-client/voxel-replay/tools/evaluate_local_binding_adjoint.py --reload
```

The [receipt](../visuaml-client/voxel-replay/evidence/local-binding-adjoint.json) stores all intervention scores, anchor collateral, fitted settings, model revisions, and cache-equivalence checks. Timings cover choosing a direction after the prefix is cached. Rescoring the edit and capturing the prefix are separate costs.
