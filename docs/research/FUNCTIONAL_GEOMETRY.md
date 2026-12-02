# Functional geometry and certified reachability in neural computation

## Abstract

A failed edit may reflect an inadequate optimizer, a direction poorly aligned with the task, or an intervention family that cannot produce the requested output. We study how to distinguish these cases on frozen causal language models. For a fixed terminal readout, the feasibility problem admits full-vocabulary witnesses and infeasibility certificates. At earlier residual locations, directional derivatives measure local sensitivity and have a separately measured approximation error. We use the former to make bounded impossibility claims and the latter to test predictive generalization. The target token is provided in both settings.

## Model and certificate

Let \(h\) be a concrete activation at a specified location, \(F\) its downstream computation, and \(U\) the allowed coefficient set for a basis \(B\). The reachable outputs are \(\{F(h+Bv):v\in U\}\). A task specifies a predicate on outputs. Here the predicate requires a declared token to beat every other token by a positive margin. This deliberately avoids relying on floating-point tie resolution. The existing exact integer/rational framework handles token-index tie semantics where ties are in scope.

At the readout, write \(F(h+Bv)=W h+WBv\). For target \(t\) and competitor \(j\), subtract their two logits and require a margin of at least \(\epsilon\). Combine these rows with coefficient-box inequalities to obtain \(Av\ge b\). A feasible point is checked through the native model readout over the entire vocabulary. If the constraints are infeasible, the audit checks \(\lambda\ge0\), \(A^\top\lambda\approx0\), and \(b^\top\lambda>0\). The latter rules out the bounded feasible set for the tested numeric problem, subject to the recorded residuals. Any violated subset can prove infeasibility of the larger intersection. The finite positive separation and coefficient box also let an independent checker bound the maximum error from a nonzero dual residual.

The basis includes the direction from the clean to the donor terminal activation and two frozen pseudorandom companions, orthonormalized before imposing the coefficient box. Alignment is task-dependent even at a fixed layer. For an affine scalar contrast and a radius \(r\) in orthonormal coefficient space, maximum gain is \(r\lVert B^\top g\rVert_2\), where \(g\) is the contrast gradient. For a box, the corresponding support function uses the weighted \(\ell_1\) norm. Neither bound certifies simultaneous satisfaction of several competing logits. Those inequalities share the same coefficients and require a feasibility check.

## Nonlinear residual experiments

We reused frozen GPT-2 and DistilGPT-2 checkpoints. Each family supplied named alternatives and two templates. The suffix was tested at an early block and a near-terminal block. Directional derivatives of the fixed token contrast were measured at the clean residual and checked against central differences. The baseline uses clean margin, confidence, edit norm, normalized layer position and gain. Geometry adds the direction's slope, alignment cosine and first-order predicted margin. Fit only on GPT-2 and other task families at calibration gains. Evaluate at distinct gains, on the omitted family, and independently on DistilGPT-2.

The clean strongest competitor can make the prediction task degenerate when the supplied target loses at every observed gain. We preserve that experiment and separately prospectively fix a task-defined rival on four additional families. A rival comparison measures a binary contrast. The full-vocabulary winner is recorded separately. Calibration maximum residuals are empirical errors from sampled inputs and doses. They carry no uniform guarantee for another suffix.

Principal angles summarize subspace overlap. If \(U\) and \(V\) are orthonormal bases, the singular values of \(U^\top V\) are the cosines of those angles. Two spaces can overlap strongly in one direction and differ in the particular task gradients that matter. For composition, \(\lVert J_B J_A\rVert_2\le\lVert J_B\rVert_2\lVert J_A\rVert_2\), but the singular vectors at the interface govern how close the actual gain is to the bound. The Natural Stories output-aware direction uses model-only symmetric donor-KL gradients, which is distinct from the scalar rival derivative in this study.

## Results

The affine solver verified 51 of 96 targets as reachable at a margin of 0.02 within the imposed coefficient box. Every other case produced a positive-separation infeasibility witness. The auditor independently checked feasible witness residuals, the returned active constraints, and the coefficient-box support bound for the dual residual. The two checkpoints and two prompt templates share vocabulary and task structure, so the cases measure coverage under this design.

The strongest-rival assay contained no positive examples at the held-out strengths. Its near-zero Brier scores offer little discrimination between predictors. In the declared-rival assay, there were 19 and 20 positive comparisons among 144 observations for GPT-2 and DistilGPT-2 respectively. Geometry reduced mean family-held-out Brier loss from 0.2680 to 0.2025 on GPT-2 and from 0.2132 to 0.1661 on DistilGPT-2. The latter predictor was trained on GPT-2, with the same exclusion of the test family. Across both assays, the full-vocabulary target won zero times at the held-out nonlinear strengths. The affine witnesses use different intervention locations and feasible sets. Their success therefore establishes a property of the allowed terminal edits.

## Claims and tests

### I-phase bounded nonlinear certificates

At the last normalization input, let \(v\) be the edit coefficients and \(q(v)\) the variance or mean squared norm with epsilon. The margin against a specific rival reduces to \(a+b^\top v+d\sqrt{q(v)}\) after multiplying by the positive denominator. For \(q(v)=[1;v]^\top G[1;v]\), the second derivative of its square root in direction \(u\) is \(u^\top G_{vv}u/\sqrt q - [u^\top (G_{v0}+G_{vv}v)]^2/q^{3/2}\). An interval lower bound on \(q\) yields an upper bound on the absolute Taylor remainder. The checker uses rational arithmetic for the supplied binary64 coefficients and rational lower and upper square-root brackets. It intersects the resulting envelope with direct interval bounds. This can rule out a box when any active competitor fails throughout the box. The union of the split children covers exactly the root region. A separate optimizer supplies coefficient witnesses and the native model recomputes every logit at those witnesses.

CROWN-family verifiers use more general bound propagation and branch-and-bound. This experiment compares interval-only bisection and the normalization-specific Taylor envelope under the same search budget, with differential evolution as the numerical search baseline. The exported formula covers the final normalization and head at a specified residual port. Earlier attention and MLP paths remain outside this certificate. [β-CROWN](https://arxiv.org/abs/2103.06624) · [I-phase comparison](I_RESULTS.md)

| Claim | Evidence and comparator | Assumptions and transfer limit |
| --- | --- | --- |
| A supplied output can be certified reachable or excluded under a declared edit family | Positive-margin full-vocabulary verification, Farkas witnesses, exact affine tie proof | Terminal linear head, fixed target, fixed rank-three coefficient box. Another box or subspace may reverse the answer. |
| Local directional response can be measured and checked | Autograd versus centered differences at two block positions | Empirical agreement on these smooth local paths. The discrepancy from a finite edit can grow with dose. |
| Geometry can aid a prospective prediction | Compare Brier loss against margin, confidence, norm and layer across held-out families and gain values | Binary rival ambiguity, sample balance and model scope determine what the test can measure. Full-vocabulary behavioral transfer requires its own evidence. |
| Geometry could inform architecture synthesis | Feasibility witnesses expose specific unsatisfied constraints | No architecture search speedup or general learning-capability theorem follows from the certificates. |
| Bounded nonlinear final normalization can be verified | 11 rational export certificates, five native witnesses, interval-only and differential-evolution baselines | Both edit directions, radius and margin are fixed. Coefficient-export rounding is outside the exact arithmetic certificate, and the Taylor envelope provided no extra coverage. |

## Reproduction

Use the research environment and recorded model revisions. From `visuaml-client/voxel-replay`, run `python -m natural_stories.geometry_confirmation GEOMETRY.json` and repeat with `--task-pair` and a separate output. The [H-phase report](H_RESULTS.md) links both receipts. Legacy exact tie proofs and the matched-dose evidence are described in [G1–G7](../PREDICTIVE_LAW_RESULTS.md).
