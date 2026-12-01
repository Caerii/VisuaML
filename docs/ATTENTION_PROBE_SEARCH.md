# Screening new attention compositions with three inputs

The earlier motif search found familiar architectures quickly, but had little advantage on new combinations. This experiment asks whether a few observed responses can tell us which candidates are worth a full fit. The search uses the same 108 attention cells, each with a geometry, a token graph, a weight rule, and a value transformation. The remaining 96 combinations exclude both the six source architectures and the six new combinations from the earlier benchmark. [Original architecture search](MOTIF_ARCHITECTURE_SEARCH.md)

## What three inputs can tell us

At a given token and channel, a candidate combines a direct term, an aggregate message from other tokens, and their product. It multiplies these three features by shared scalar weights. Given a candidate and three input arrays, we can calculate its features without knowing the weights. Subtract the output of the first input from the outputs of the other two. After flattening the observed differences, every possible response of that candidate lies in the span of at most three vectors, one for each feature difference.

An orthogonal projection gives the nearest possible response in this span. The RMS residual is a lower bound on the mismatch for any choice of weights. If individual output measurements have absolute error at most `ε`, each difference can have error at most `2ε`. A residual above `2ε` therefore rules out the candidate under the assumed model and error bound. A low residual earns the candidate a closer look.

We compared two ways to spend the same three target calls. The first uses three independently drawn inputs. The second keeps one base input and changes one token at a time, at two different positions. It reads the same number of output coordinates as the first. At an observer whose own value `x` stays fixed, the direct feature difference is zero and the response simplifies to

`Δoutput = (valueWeight + productWeight × x) × Δaggregate`.

The response space for the entire targeted probe now has at most two dimensions. At observers present in both differences, the two changes must also be proportional to the candidate's two changes in aggregate message. Cross-multiplying checks the relation without dividing by a possibly zero response. If both predicted changes are zero, both measured changes should be zero in the exact model. We test this more permissive rule by allowing every observer coordinate to have its own proportionality factor. The measured mismatch is a lower bound on the shared-weight mismatch. Lean checks the cancellation and cross-multiplication identities over integers. The real identities follow by the same polynomial expansion. [Lean check](../visuaml-client/voxel-replay/proofs/AttentionProbeCancellation.lean)

## What the comparison measures

Search completes at most 24 full fits per case and stops when a candidate passes independent validation. The policies use either a fixed shuffled order, the frozen source library, the response projection for three independent inputs, the response projection for two token edits, the more permissive observer relation, or the token-edit error bound followed by source-library order. The last policy first tries candidates consistent with the declared noise bound and uses the library order within that group.

The two probe methods precompute candidate responses for two shared input shapes and score all 108 candidates online using the cached bases. Each score is itself a small least-squares residual. The common 24-fit budget counts only the subsequent full fits, which estimate three weights from separate observations and check them on separate validation data. The shuffled and library baselines do not require the extra three target calls. Observation noise is uniform within the declared amplitude and applies to the probe responses only. Full fit and validation data are clean. Each selection also passes a new state shape and a six-step rollout against an independent scalar implementation. Six negative controls use rules outside the grammar.

## Local results

Each cell below gives successful selections out of 96 unseen combinations within 24 full fits. The number in parentheses is the median number of full fits executed, including cases that reached the budget without a match.

| Ordering policy | No probe noise | Noise ≤ 0.001 | Noise ≤ 0.01 | Noise ≤ 0.03 |
| --- | ---: | ---: | ---: | ---: |
| Shuffled | 20 (24) | 20 (24) | 20 (24) | 20 (24) |
| Source motif library | 16 (24) | 16 (24) | 16 (24) | 16 (24) |
| Three independent inputs | 96 (1) | 96 (1) | 96 (1) | 96 (1) |
| Two targeted edits | 96 (1) | 96 (1) | 96 (1) | 96 (2) |
| Observer relation | 91 (1) | 91 (1) | 90 (2) | 66 (12) |
| Targeted error bound, then library | 96 (1) | 96 (1) | 60 (15) | 16 (24) |

The clean response spaces had rank three for independent inputs and rank two for targeted edits throughout the grammar. Under the largest noise bound, the conservative test retained a median of **10 candidates** with independent inputs and **all 108** with targeted edits. The true candidate remained compatible on every in-grammar trial at all four noise levels. The more permissive observer relation had weaker discrimination, as expected from allowing different weights at different coordinates. Its residual never exceeded the shared-readout residual across all candidates and trials.

No policy selected a model for any of the six controls. With exact probes both shared-readout projections ruled out the entire grammar for those six cases. Under noise up to 0.01, the targeted bound admitted every candidate for each of the three attention blends, while the independent-input bound still excluded them all. The later validation provided an additional check when probe evidence alone was inconclusive. The source library retained its original strength on familiar structures, with six successes out of six.

The small fixed panel cache for both shapes and both input policies took 168 ms to build once in this run. For the largest noise level on new compositions, the median cached ranking took 0.24 ms for independent inputs and 0.17 ms for targeted inputs. Median full-fit and validation time was 0.94 ms and 1.60 ms, respectively, versus 11.27 ms for shuffled search and 11.14 ms for the library ordering. These local single-threaded measurements exclude the three target calls, source harvest, independent size and rollout verification, and the one-time cache build from per-case timings. The worst rollout mismatch among the cases accepted was below 7e-16.

Here the full input changes gave a stronger identification signal. Targeted edits exposed a relation that is useful for interpreting the network even when it is too weak to identify the architecture on its own. The reusable numerical object is the candidate's response space for a specified set of input and output coordinates and a declared readout model. Its evidence covers a fixed synthetic grammar of tensor update rules with linear readouts.

## Reproduce locally

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python visuaml-client/voxel-replay/tools/evaluate_motif_probe_search.py --reload
lean +leanprover/lean4:v4.35.0 visuaml-client/voxel-replay/proofs/AttentionProbeCancellation.lean
```

[Local measurements and full search outcomes](../visuaml-client/voxel-replay/evidence/motif-probe-search.json)

[The adaptive sparse-probe study](ADAPTIVE_ATTENTION_PROBES.md) gives each measurement only two scalar outputs and checks whether choosing later inputs based on earlier responses improves a four-candidate shortlist.
