# VisuaML consolidation and confirmation

The two research programs share frozen model interventions and independent checks. The computational program asks which edits and compositions are possible and what they cost. The comparative program asks whether measured model computations predict human data beyond simple covariates. See the claim matrices in the three manuscripts for the assumptions behind each result.

## H1 — Natural Stories confirmation

The full-coverage plan was committed as `69c9ba1` before model outputs were read. Registration yielded 8,234 mutually eligible words, including the 640 pilot words, and 741,461 positive quality-filtered trials from 180 readers before the final RT bounds. It uses the original two tokenizers, donor design, rank-four interventions, control draws, lexical covariates and story-held-out statistics. The official replay reproduced the 0.4113 normalized score. On 803,599 common trials, the same DistilGPT-2 predictions correlated **0.3566** with packaged times, **0.2746** with corrected same-word times and **0.3639** with corrected next-word times. The alignment reproducer separately records the current-word and lagged-surprisal regressions under those three assignments. [Frozen plan](../H1_CONFIRMATION_PROTOCOL.md) · [Alignment note](NATURAL_STORIES_ALIGNMENT_NOTE.md)

On 679,392 corrected primary trials, GPT-2 clean surprisal improved held-out reading-time prediction by **0.000212 log-ms MSE** (95% story interval 0.000020 to 0.000404). The targeted edit hurt native whole-word prediction by **0.129 bits** more than the structured control and **0.133 bits** more than the isotropic control on the prespecified context-sensitive subset. Both native intervals excluded zero. The matched human-loss estimates were near zero. The threshold-adjusted structured comparison was **−0.0000216** (95% story interval −0.0000410 to −0.0000022 and joint story/reader interval −0.0000401 to −0.0000031). Excluding the 640 pilot items gave −0.0000230 (joint interval −0.0000419 to −0.0000045). For this checkpoint and fixed cross-fit analysis, the data rule out the prespecified 10%-of-clean-gain contribution.

Qwen's targeted native losses exceeded the structured control by **0.154 bits** (95% story interval 0.127 to 0.181) and the isotropic control by **0.168 bits** (0.136 to 0.200). The larger run supports native computational relevance in both checkpoints. Qwen's clean reading-time gain was **0.000166** in log-ms MSE (95% story interval −0.000010 to 0.000343), leaving the primary human gate inconclusive. Excluding the pilot items ruled out the threshold under story-only inference, while the joint story/reader interval crossed it. The untrimmed sensitivity supported a clean gain and disfavored the practical threshold. The full-coverage experiment still has ten independent story units.

Both checkpoints passed all 8,234 identity, invariance and cleanup checks. The aggregate auditor independently recomputed each reported loss from saved private reader totals, verified that structured control draws came from other stories, checked equal doses, and confirmed that all 640 pilot stimuli were registered identically in the full run. [Full native and human results](../../visuaml-client/voxel-replay/evidence/local-h1-confirmation.json)

## H2 — Cognitive replication and neural pilot

The source rank-four GPT-2 directions were fit on the previously registered Natural Stories text/model inputs and frozen before fitting either readout. Provo retained **82,275 trials over 1,540 words and 54 texts from 84 participants**. Clean surprisal improved first-pass gaze prediction beyond lexical controls by 0.000508 mean log-ms MSE (95% text/reader interval 0.000066 to 0.000952). The targeted edit did not reliably weaken word prediction beyond the two matched controls. Its behavioral effects also ran in the opposite direction to the selective-loss hypothesis, with joint intervals spanning zero.

Pereira held out 24 story groups covering **243 sentences, 8,031 voxels and six participants**. The clean hidden-feature encoding model performed worse than the lexical-plus-clean-surprisal baseline by 0.0278 normalized SSE (95% story interval 0.0141 to 0.0415). The targeted edit produced no reliable selective degradation. The full edit slightly improved the fixed encoding readout. This null and contrary evidence applies to the chosen representation, ridge readout and matched-donor design. [Comparative receipt](../../visuaml-client/voxel-replay/evidence/local-h2-comparative-gpt2.json) · [Comparative manuscript](COMPARATIVE_LANGUAGE_MECHANISMS.md)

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

Run the commands from `visuaml-client/voxel-replay` with the [locked environments](../NATURAL_STORIES_RESULTS.md). Keep raw data, private trials, checkpoints and intermediate activations outside the repository. The datasets and local checkpoint identities are verified by content digest. The experimental receipts are aggregate evidence and use local timing.

```powershell
python -m natural_stories.prepare DATA/naturalstories DATA/confirmation --full
python -m natural_stories.predict DATA/confirmation qwen
python -m natural_stories.predict DATA/confirmation gpt2
python -m natural_stories.score DATA/confirmation
python -m natural_stories.score DATA/confirmation --exclude-manifest DATA/run/manifest.json.gz
python -m natural_stories.alignment_impact DATA/naturalstories DATA/futrell-packaged.nc DATA/confirmation DATA/full-impact.json
python -m natural_stories.confirmation_receipt DATA/confirmation DATA/run DATA/full-impact.json DATA/confirmation-receipt.json --protocol-commit 69c9ba1
python -m natural_stories.comparative DATA DATA/run DATA/comparative-gpt2.json --device cpu
python tools/audit_h_studies.py evidence DATA/scope-checkpoints
lean proofs/UnaffectedDagRepair.lean
```

For H2, place the Open Science Framework eye-tracking and predictability CSVs in `DATA/provo-eye.csv` and `DATA/provo-norms.csv`. Use `DATA/pereira.nc` for the Brain-Score Language assembly. GPT-2 is the single H2 checkpoint because it passed both matched native controls in the original study. [Provo eye tracking](https://osf.io/download/a32be/?direct&version=2) · [Provo norms](https://osf.io/download/e4a2m/?direct) · [Brain-Score Pereira assembly](https://brainscore-storage.s3.amazonaws.com/brainscore-language/assy_Pereira2018_language.nc)
