# How attention changes when the query moves

The [fixed-query studies](LOCAL_GPT2_ATTENTION_COMPOSITION.md) could store all unchanged tokens as one weighted average. Changing the query changes how it scores every key. The old average loses the information needed to predict those new weights.

Two keys make the distinction concrete. Give both tokens equal weight and let their values be +1 and −1. The clean output is zero. If a moving query raises the positive token's logit and lowers the negative token's logit, the output moves upward. Reversing which key goes with which value makes the output move downward from the same clean average. For a small query change, the useful extra information is the covariance between each token's logit change and its value.

## What to cache

Fix one direction for the query change. For each head, let `pⱼ` be the clean probability of token `j` and let `zⱼ` be the change in its attention logit per unit of motion in that direction. Subtract the clean weighted mean of `z` from every `zⱼ`, which leaves the softmax unchanged. At step size `s`, the output is

```text
sum_j p_j exp(s z_j) v_j  /  sum_j p_j exp(s z_j).
```

Before evaluating any step sizes, store one scalar and one value vector per polynomial degree. At degree `k` those are `sum_j p_j z_j^k/k!` and `sum_j p_j z_j^k v_j/k!`. Horner evaluation then updates the numerator and denominator without a new pass over the keys. The derivative at zero is the degree-one vector coefficient, which is the clean attention-weighted covariance between the values and the projected logit changes. The experiment checks that derivative against independent automatic differentiation of dense softmax.

For an arbitrary infinitesimal query motion, the per-head Jacobian is the attention-weighted cross-covariance of values and keys, scaled by the attention logit scale. Its output lies in the span of value differences. Its response vanishes in query directions that add the same logit offset to every visible key. These statements describe the local gradient through the query port with keys and values held fixed.

There is a conservative error bound. Let `r = max_j |s z_j|` over the visible tokens and `V = max_j ||v_j||₂`. The error in each exponential through degree `n` is bounded by `exp(r) |s z_j|^(n+1)/(n+1)!`. Averaging these bounds under the clean attention probabilities bounds the scalar mass error. Multiplying by `V` bounds the weighted numerator error. The exact output is a convex combination of the values, so it has norm at most `V`. With a positive approximate denominator, the resulting output bound is twice the averaged exponential bound times `V`, divided by that denominator. The averaged bound uses one extra scalar moment per degree. It gives less weight to extreme logits on tokens the query barely attends to. The runner compares it with the uniform bound that uses the largest logit magnitude for every token, and checks it against dense float64 replay for every head and trial.

## Local experiment

The test uses GPT-2 blocks 7 and 11 and 48 held-out prompts. At each readout, an actual edit to the preceding MLP defines a direction of motion for the native query. The experiment then varies only that query at the readout, from one-quarter to four times the measured displacement. Hooks check that the key and value tensors stay bit-identical. Degree zero reuses the old average. Degree one adds the derivative, and higher degrees keep higher moments. The experiment includes the native eager attention output and a dense float64 calculation starting from the recorded clean probabilities.

The cached moments apply to that query direction at that readout and to fixed keys and values. A new direction needs additional information or a new preparation pass. This study measures approximation error in the attention head outputs.

## Results

| Block | Query move | Linear error | Degree-2 error | Degree-4 error | Degree-8 error |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 7 | Native displacement | 5.20% | 0.359% | 0.00112% | 0.000755% |
| 11 | Native displacement | 5.31% | 0.637% | 0.00430% | 0.000429% |
| 7 | Four times native | 19.08% | 4.96% | 0.180% | 0.000206% |
| 11 | Four times native | 17.77% | 7.71% | 0.846% | 0.00535% |

Errors are RMS head-output error divided by the RMS measured change from the clean output. The old average misses that change in full. At the native displacement, the degree-eight replay agrees with dense float64 replay closely enough that the discrepancy with the native float32 run is dominated by the difference between the dense float64 and native paths. At four times native, the larger maximum centered logit shift at block 11 (2.36 versus 1.76) coincides with higher truncation error.

At four times native and degree eight, weighting the bound by attention probability reduced the maximum per-head bound by 590× at block 7 and 23× at block 11 compared with using the maximum logit shift for every token. The tighter bounds still exceeded the maximum observed dense errors by about 23× and 36×, respectively. The bound covers polynomial truncation against the dense float64 calculation. The native comparison also includes floating-point differences.

## Reproduce locally

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
python visuaml-client/voxel-replay/tools/evaluate_local_gpt2_query_moments.py --reload
```

[Raw measurements](../visuaml-client/voxel-replay/evidence/local-gpt2-query-moments.json)

The [query learning experiment](LOCAL_GPT2_QUERY_LEARNING.md) tests whether this covariance can identify update directions that transfer to new prompts.
