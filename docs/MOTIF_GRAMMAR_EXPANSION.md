# Building an attention composition when a single motif fails

A search needs a way to respond when its best candidate cannot reproduce an observed network. This experiment keeps the original 108 single-attention rules and tests an extension that adds two branches together. It asks whether the error left by a good single branch tells us which second branch to try. It also asks whether the discovered graphs help identify new systems with different parameters. [Previous sparse-probe study](ADAPTIVE_ATTENTION_PROBES.md)

## What the search can build

Each branch returns a message and its product with the current state. A composition adds both branches' features to a shared linear state term. It fits five scalar coefficients for two branches. The expansion has 112 branch choices, comprising the 108 attention motifs and four declared feature maps that use a cube, token offsets with sine or tanh, or a channel offset with sine. This gives 6,216 unordered pairs. The search discovers which declared branches to combine and how much to weight them.

The first stage tries the original attention grammar. If none of its candidates validates, the expansion policies propose up to 12 pairs for full fitting and validation. All use the same separate fit and validation arrays. The screen sees one batch of three input arrays with either clean outputs or uniformly bounded measurement noise of 0.015 per scalar. The fit, validation, and new-shape checks use separate clean arrays. A scalar reference implementation also checks six steps of the inferred update rule from a different starting state.

## What the residual tells us

Think of a candidate branch as the space spanned by the outputs it can produce as its weights vary. To find what a second branch adds, first subtract the projection of the observed output onto the shared state and first branch. Then subtract the same projection from each feature of the second branch. Only the part of that second branch pointing outside the original space can explain anything new.

If `U` is the original feature span, `r = (I − P_U)y` is its residual and `C = (I − P_U)B` is the second branch after removing overlap, the reduction in squared error is exactly `||P_C r||²`. This uses orthogonal projections and the usual partial-regression identity. The numerical check compared both screening algorithms with 240 direct least-squares fits. Lean checks the underlying squared-energy identity over integer vectors. [Lovell's partial regression study](https://cowles.yale.edu/node/145881) · [Lean check](../visuaml-client/voxel-replay/proofs/ResidualComposition.lean)

Trying partners for the best one or eight single branches uses that reduction to rank proposals. It can miss a pair when neither branch scores well on its own. The joint screen drops that parental restriction. It represents each pair's combined action with a four-column Gram matrix after removing the shared state. A small eigendecomposition gives its projected energy while ignoring numerically null directions. The algorithm screens all pairs without running thousands of full fits on separate data.

## Local discovery results

The table gives exact structural recoveries within 12 full pair fits per case with probe noise bounded by 0.015. The median number of full fits for the joint policy was one in each recoverable cohort. All eight single-attention controls passed the original stage.

| Generating system | Shuffled | Sum of individual scores | One parent plus residual | Eight parents plus residual | Joint screen |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unseen attention pair (14) | 0 | 3 | 7 | 14 | **14** |
| Attention plus local feature (12) | 0 | 5 | 12 | 12 | **12** |
| Opposing branches (12) | 0 | 4 | 3 | 6 | **12** |
| Earlier out-of-grammar examples (2) | 0 | 0 | 2 | 2 | **2** |
| Three branches or multiplicative coupling (6) | 0 | 0 | 0 | 0 | 0 |

The clean joint screen also recovered all 40 pairs. The eight-parent method recovered 33 of 40 clean and 34 of 40 with noisy probe outputs. The groups where it struggled were formed by changing only attention geometry and assigning the two message branches nearly opposite weights. A branch can be necessary even when its isolated contribution poorly predicts the final output. Both historical controls now have an explicit representation. One uses two attention branches and the other adds a rolled sine to a cubic feature. The worst discovery rollout error among accepted pairs was below 3.3e-15.

The joint screen scored 6,216 pairs at acquisition time, versus 860 unique pairs for the eight-parent screen and 111 for the single-parent screen. These counts exclude the original stage, which tries all 108 single rules when no single rule verifies.

## Reusing the harvested graphs

The experiment froze the 40 verified graphs before generating a second set of targets. Ten use sampled graphs from the frozen library with newly drawn coefficients. Ten use new graphs excluded from the discovery cases. The probe and independent checks all use larger shapes than the discovery phase. Both policies use the same joint score and up to four full fits.

For recurrent graphs, searching the frozen library recovered 10 of 10 from 40 candidates, with a median of one full fit. The full grammar also recovered 10 of 10 with the same median after scoring 6,216 candidates. For novel graphs the library recovered zero and the full grammar recovered all 10. This demonstrates reuse of graph structure across shapes and coefficient draws. The six three-branch or multiplicative controls had no accepted pair within the fit budget.

In a separate single-threaded local measurement on the larger probe batch, ranking the 40 frozen pairs took 1.44 ms median, versus 22.48 ms for all 6,216. The eight-parent screen took 13.08 ms. The median covers 21 warmed repetitions per policy, including the pair calculations and sorting from already built feature panels. It excludes target calls, feature extraction, full fitting, and validation.

## Reproduce locally

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python visuaml-client/voxel-replay/tools/evaluate_motif_grammar_expansion.py --reload
lean +leanprover/lean4:v4.35.0 visuaml-client/voxel-replay/proofs/ResidualComposition.lean
```

[Local measurements and reusable graphs](../visuaml-client/voxel-replay/evidence/motif-grammar-expansion.json)

[The coupled grammar experiment](COUPLED_MOTIF_GRAMMAR.md) revisits the six failed controls with additive triples and multiplicative pairs. It also measures when a probe can identify which gate belongs to each branch.
