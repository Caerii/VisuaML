# VisuaML consolidation and confirmation

The two research programs share frozen model interventions and independent checks. The computational program asks which edits and compositions are possible and what they cost. The comparative program asks whether measured model computations predict human data beyond simple covariates. See the claim matrices in the three manuscripts for the assumptions behind each result.

## H1 — Natural Stories confirmation

The full-coverage plan was committed as `69c9ba1` before model outputs were read. Registration yielded 8,234 mutually eligible words, including the 640 pilot words, and 741,461 positive quality-filtered trials from 180 readers before the final RT bounds. It uses the original two tokenizers, donor design, rank-four interventions, control draws, lexical covariates and story-held-out statistics. The original official result remains 0.4113 normalized. The alignment reproducer compares exact trial keys and records the held-out regression under all three time assignments. [Frozen plan](../H1_CONFIRMATION_PROTOCOL.md) · [Alignment note](NATURAL_STORIES_ALIGNMENT_NOTE.md)

## H2 — Cognitive replication and neural pilot

The source rank-four directions were fit on the previously registered Natural Stories text/model inputs and frozen before fitting either readout. Provo checks first-pass gaze conditional on fixation. Pereira checks encoding on the 243-sentence experiment, holding out story groups and weighting participants equally. The cohorts, stimulus lengths, outcome units and readouts differ. [Comparative manuscript](COMPARATIVE_LANGUAGE_MECHANISMS.md)

## H3 — Certified functional geometry

For a supplied target and a rank-three coefficient box, **51 of 96** terminal cases had a full-vocabulary-verified positive-margin witness. The other **45** had checkable infeasibility certificates. In the nonlinear analysis, neither checkpoint reached the proposed top token at the sampled held-out strengths. The strongest-rival classifier observed no positive cases. A separate assay with a declared rival in four new families had both classes, and geometry improved mean held-out Brier loss from **0.2680 to 0.2025** on GPT-2 and from **0.2132 to 0.1661** when transferred from GPT-2 to DistilGPT-2. The independent central-difference derivative differed from autograd by at most 0.00044 across both assays. No approximation-error claim outside the sampled contexts and strengths follows. [Geometry manuscript](FUNCTIONAL_GEOMETRY.md) · [Strongest-rival receipt](../../visuaml-client/voxel-replay/evidence/local-h3-geometry.json) · [Declared-rival receipt](../../visuaml-client/voxel-replay/evidence/local-h3-task-pair.json)

## H4 — Learning dynamics

Each arm used matching parameter shapes, the same 480 optimizer steps, the same per-seed example order and the same dense layer multiplication counts. The explicit nonlinear routing operations differed. Three runs per arm yield 60 hashed weight snapshots. Average exact execution on held-out wrapper combinations was **90.8%** dense, **95.5%** scope-supervised, **93.7%** structured latent and **93.1%** modular. All four had zero false activations on that held-out composition fixture after training. On authorized items at depth four, exact execution was **34.5%**, **58.3%**, **50.5%** and **50.7%**, respectively. In the altered binding distribution, the independently measured binding head rose from **13.8%** dense to **71.4%** scope-supervised. The symbolic parser scored 100% on these typed fixtures.

Adding early geometry, causal influence and binding measures to early execution accuracy reduced held-out-seed final forecast error from **1.85 to 1.47 percentage points**. The twelve trajectories use three shared seeds and four correlated variants. The result is a descriptive prediction on controlled learners. [Longitudinal receipt](../../visuaml-client/voxel-replay/evidence/local-h4-h5-development.json)

## H5 — Proposal competence and motif retrieval

The joint classifier failed the 10% top-one validity gate at each tested budget. A model with separate outputs passed at **256 examples** in all three seeds. The irrelevant-feature arm and retrieved-feature arm also crossed at **256**, and both base and retrieval models achieved 100% top-one on both held-out slices at 384. The effect of adding the motif feature changed with data budget. On the full held-out slice at 64 examples, it improved top-one validity from **2.6% to 7.8%**. At 256 examples it reduced validity from **91.4% to 67.2%**. Retrieval did not reduce measured sample budget to criterion. At 384 examples, direct symbolic solve and verification took roughly 0.35 ms per full held-out batch. Learned factorized inference plus the capped verification loop took roughly 1.14 ms, before training. The test uses modular equations with independently checked witnesses, and the holdouts share some constituent operand pairs. It measures competence through validity. The separate original G6 conjunction of generation validity and authorization remains unestablished. [Proposal receipt](../../visuaml-client/voxel-replay/evidence/local-h4-h5-development.json) · [Earlier G6 evidence](../PREDICTIVE_LAW_RESULTS.md)

## H6 — Dynamic computational complexity

Compare three DAG sizes, three fan-out layouts and three update distributions, with two held-out seeds each. All **2,160** updates match full recomputation under scan-based memoization, reverse invalidation and verified reverse invalidation. In-process verification rejected a corrupted named cache entry in every workload. Median end-to-end speed ratios versus full recomputation were **12.4×**, **21.8×**, and **2.31×** respectively. Verified repair won 38/54 workloads. For early-heavy updates its median was **0.41×** full speed and for late-heavy updates it was **4.80×**. The range was **0.10× to 9.22×**. Authentication, hashing, root maintenance and degree of fan-out can dominate otherwise cheap recomputation. A layout selected by measured training cost was the fastest of the three in **11/18** held-out instances and up to **2.56×** slower than selecting after the fact. The layouts implement different synthetic programs. [Profile and choices](../../visuaml-client/voxel-replay/evidence/local-h6-dynamic-repair.json) · [Systems manuscript](VERIFIED_INCREMENTAL_REPAIR.md)

## H7 — Manuscripts and evidence

1. [Functional geometry and certified reachability in neural computation](FUNCTIONAL_GEOMETRY.md)
2. [Dependency-aware verification and repair of compositional neural programs](VERIFIED_INCREMENTAL_REPAIR.md)
3. [Causal tests of computational motifs in artificial and human language processing](COMPARATIVE_LANGUAGE_MECHANISMS.md)

To reproduce, run the script commands in each manuscript from `visuaml-client/voxel-replay`. Use the [locked environments](../NATURAL_STORIES_RESULTS.md) and keep raw data, private trials, checkpoints and intermediate activations outside the repository. The datasets and local checkpoint identities are verified by content digest. The experimental receipts are aggregate evidence and use local timing.
