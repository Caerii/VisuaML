# Choosing what to observe next in an attention network

The earlier study identified attention compositions by observing many output coordinates on three inputs. This study gives the search **two scalar outputs per input** and lets it choose its next input from a fixed bank. A policy must decide whether a new measurement will distinguish the remaining architectures while accounting for uncertainty about the weights within each one. [Three-input study](ATTENTION_PROBE_SEARCH.md)

## The sparse observation experiment

Each of the 108 candidates computes three features for any input, and its output is a weighted sum of those features. We precompute the features at two output positions for each of 24 possible queries. A policy sees the feature table, the declared noise level, and the two measured outputs when it makes a query. It does not see the target identity, the weights used by the independent target implementation, or the measurements for queries it skipped. Every policy gets five distinct queries and shares the same first query. If two policies choose the same query on the same case they receive the same measurement and noise.

For each architecture, the policy starts with the same zero-centered Gaussian prior over three readout weights. The scale is 0.35, broader than the range used to generate the target weights. Each measurement updates both the weight estimates within a candidate and the probability of the candidate itself. The update accommodates unknown coefficients analytically because the output is linear in them. A separate joint Gaussian computation verified the sequential posterior across all 108 architectures.

The benchmark uses 96 combinations excluded from the original search study, split across two input shapes. It retests them at three Gaussian noise levels. Independent larger-shape and six-step rollout validation run after ranking and use clean outputs. The full verifier can check at most four candidates. Two negative controls per noise level use rules outside the grammar.

## What makes a query useful

A query can have a wide range of predicted outputs because an architecture's weights are uncertain, because different architectures predict different values, or both. Consider two candidate architectures whose predicted distributions coincide. Even if the next two measurements vary wildly, their values cannot tell the candidates apart. Predictive variance is an acquisition baseline. Model identity has its own information objective. [Bayesian model discrimination](https://pmc.ncbi.nlm.nih.gov/articles/PMC8924111/)

For proposed measurement `Y` and candidate label `M`, the mutual information is `H(Y) − E[H(Y | M)]`. Each conditional output here is Gaussian. The combined distribution is a mixture, so the code upper-bounds its entropy using the Gaussian with the same mean and covariance and subtracts the weighted conditional Gaussian entropies. The upper bound follows from nonnegative relative entropy to that moment-matched Gaussian. A query with the largest bound can differ from one with the largest actual information gain.

When the budget is four full fits, a different objective is the probability that the correct label is in the four chosen candidates. After seeing a measurement, that probability is maximized under the assumed model by choosing the four largest posterior masses. Before seeing it, we can average that top-four mass over possible measurements. The lookahead estimates the average using 24 simulated measurements with stratified candidate labels and paired Gaussian draws. Those simulations use the candidate models and consume no target observations. The policy is one-step greedy at every round.

The five policies are a fixed shuffled order, a fixed ranking by the initial information bound, adaptive predictive variance, adaptive information bound, and adaptive expected top-four mass. They all use the same posterior update and clean verifier.

## Local results

The table shows successful verifications out of 96 unseen combinations after five queries and at most four full fits.

| Policy | σ = 0.003 | σ = 0.03 | σ = 0.075 |
| --- | ---: | ---: | ---: |
| Shuffled | 96 | 59 | 27 |
| Fixed information ranking | 96 | 74 | 37 |
| Adaptive predictive variance | 96 | 88 | 31 |
| Adaptive information bound | 96 | 81 | 39 |
| Adaptive expected top-four mass | 96 | 82 | 39 |

At the low noise level, the fixed policies already reached 96 of 96 after three queries. At moderate noise, expected top-four mass put the right architecture in the shortlist in 60 cases after three queries, versus 50 for fixed information and 55 for each other adaptive policy. After the fifth query, predictive variance led the four-fit result, with 88 verified. At the highest noise level the two decision-oriented adaptive methods reached 39 each, a small gain over the 37 for fixed information. Choosing the single most likely architecture gave a different picture. At that high noise level the expected-shortlist policy ranked the generator first in 18 cases, versus 16 for fixed information.

Every selected model also passed the new-shape and rollout checks, with the worst rollout discrepancy below 1.0e-15. None of the six out-of-grammar trials passed clean validation. On the low-noise local sine case every policy assigned essentially all probability to a wrong architecture before validation. Those probabilities are relative to the assumed finite model set. Confidence inside a closed grammar cannot establish that the underlying mechanism belongs to it.

Fixed and shuffled inference took about 2 ms per case at moderate noise, variance and information adaptation about 10 ms, and expected-shortlist lookahead about 41 ms. The bank for both shapes took 110 ms to prepare once. These single-threaded medians cover proposal selection, posterior updates, and candidate ranking across five queries. They exclude the target calls, clean fitting and validation, and independent replay. The most expensive acquisition did well with three calls at moderate noise, while its extra simulation yielded little by the fifth call. The payoff from adapting depends on how many measurements are available, the noise, and the decision the shortlist has to support.

## Reproduce locally

```powershell
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
python visuaml-client/voxel-replay/tools/evaluate_adaptive_motif_probes.py --reload
```

[Raw query orders, ranks, and verified rollouts](../visuaml-client/voxel-replay/evidence/adaptive-motif-probes.json)

[The grammar expansion study](MOTIF_GRAMMAR_EXPANSION.md) investigates what to try after the single-attention grammar fails verification. It recovers explicit two-branch rules for the two original control mechanisms.
