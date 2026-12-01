# How edits to different tokens compete for attention

The [single-token replay](LOCAL_QWEN_ONE_TOKEN_ATTENTION.md) compressed the rest of the prefix to one weighted average. The same idea works for several independently edited source tokens. The unchanged positions form one bucket. Each edited position has its own key and value trajectory. Normalize the bucket and the edited positions together.

## What prevents the effects from simply adding

Write the clean attention output as a weighted sum of values. Choose units where the clean masses add up to 1. For source `i`, let `aᵢ = pᵢ(expm1(Δℓᵢ))` be the change in its mass, where `pᵢ` is its original attention probability and `Δℓᵢ` is its logit change. Let `eᵢ` be the change in the output when we apply just this source's edit. Its weighted-sum numerator therefore changes by `(1 + aᵢ)eᵢ + aᵢ H`, where `H` is the clean output.

The weighted-sum numerator adds the individual changes. The output divides by the **shared** sum of masses. If `A = Σᵢ aᵢ`, the full output change is

```text
Σᵢ (1 + aᵢ)eᵢ / (1 + A)
  = Σᵢ eᵢ − [Σᵢ (A − aᵢ)eᵢ] / (1 + A).
```

So an isolated edit's contribution is rescaled by the other edits' net change in attention mass. If every key stays fixed, all the mass changes vanish and the value edits do add exactly. The joint output change also lies in the span of the isolated changes for the same edit strengths, at one head and one query. Its coefficients are positive because both the isolated and joint sums of masses are positive.

For example, start with three equally weighted tokens, each sending a value of 0. An edit doubles one token's mass and changes its value to 1. Either edit alone gives an output of `2 / 4 = 0.5`. The two edited tokens together give `(2 + 2) / 5 = 0.8`. Adding the isolated effects would give 1 because it would use two separate normalizations.

The identity uses a fixed query, mask, and positions. Each source must follow the same key and value trajectory whether edited alone or alongside the other sources. These conditions hold for token-local edits applied just before the attention layer in this experiment. Changing earlier layers can break them by changing the readout query or by changing what other tokens have already computed. Heads can also have different rescaling coefficients, so the span statement applies head by head. The same shared normalization can produce higher-order interactions even when the edits themselves are independent.

For motif discovery, shared normalization gives a baseline for interaction measurements. A pair or triple contrast can appear even when the input edits are independent. If this formula already accounts for the contrast, the measurement can be explained by competition within one attention head. A residual beyond this baseline motivates checking whether the query, another token's state, or a later computation also changed.

## Local study

The experiment edits the three earlier name occurrences on 48 held-out prompts in the pinned Qwen2.5-0.5B checkpoint. At each occurrence, block 21's two gate factors are scaled by `1 + t` and `1 − t` on the previously selected channels. Block 22's final-token query stays fixed. The experiment runs all eight combinations of turning those edits off or setting them to `t = 0.9`, and two unequal-strength combinations. The baseline adds full isolated edit effects, so it already includes each edit's own nonlinear trajectory.

The eight corners also let us measure the pair and triple interactions. For two sites, subtract the two isolated effects from the joint effect. For three sites, subtract the isolated effects and pair interactions from the all-on effect. Each pair is measured with the third site off. The downstream name-margin audit is run on the three trials with all sites active. The reported margin uses both later gates at strength 0.75 and block 23's readout attention clamped, as in the earlier experiment.

### Results

| Edited sites by order in the prompt | Measured interaction RMS | Compact error relative to measured interaction |
| --- | ---: | ---: |
| First and second | 0.02550 | 0.0141% |
| First and third | 0.01130 | 0.0316% |
| Second and third | 0.02117 | 0.0171% |
| All three | 0.000809 | 0.618% |

The additive baseline predicts zero for every mixed contrast. With all three strengths set to 0.9, its total head-output error was 2.10% of the measured change in RMS terms. The compact error was 0.000923%. In the downstream name margin the errors were 0.00724 and 0.00000269 logits RMS, respectively. The maximum absolute source-probability error across all ten trials was 1.31e-6. The repeated-name-only head change agreed with the previous single-token receipt.

## Reproduce locally

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
python visuaml-client/voxel-replay/tools/evaluate_local_qwen_attention_composition.py --reload
lean +leanprover/lean4:v4.35.0 visuaml-client/voxel-replay/proofs/AttentionEditCompetition.lean
```

The Lean proof checks the denominator-cleared correction identity over arbitrary lists of integer pairs. A separate float64 check matched dense softmax with as many as 31 edited sources. The model receipt records floating-point agreement with Qwen, and its scope is one attention layer and one fixed readout per prompt. [Measurements](../visuaml-client/voxel-replay/evidence/local-qwen-attention-composition.json) · [Lean proof](../visuaml-client/voxel-replay/proofs/AttentionEditCompetition.lean)

The [GPT-2 replication](LOCAL_GPT2_ATTENTION_COMPOSITION.md) tests the same mixture at two depths with centered LayerNorm and packed attention projections.
