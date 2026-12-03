# When does a verified factual edit need refinement?

The earlier [seed-refinement study](DISTRIBUTED_FACTUAL_ATTENTION.md) improved two saved Qwen edits from 3/12 to 12/12 joint held-out reads. This run evaluates five new codes and a rule for spending less refinement time. Each record has a distinct archive value, old notebook value, and replacement notebook value.

## Prospective protocol

We first require the clean model to return the original notebook code, archive code, and country exactly. The donor-free editor then fits a seed using only the direct queries. A seed is admitted only after serial greedy generation produces the replacement and both protected answers. If seed acquisition fails, the original cache remains active and the failure stays in the all-eligible denominator.

An admitted seed gets one answer-free sentinel sentence. The correction, when requested, uses the direct and sentinel queries only. It makes one additive sparse proposal of radius 3.5 and verifies three fractions as native serial reads. The chosen correction must preserve the entire direct read, including the replacement, and both sentinel guards. If the candidate fails those checks or its sentinel ranking is no better, the original seed stays active.

| Policy | Rule |
| --- | --- |
| Seed only | Keep the verified seed |
| Always refine | Try the correction on every admitted seed |
| Exact gate | Refine if any answer fails on the sentinel |
| Margin gate | Use the exact gate and also refine if the replacement's first-token sentinel margin is below 0.5 |
| Corrected-text rebuild | Prefill the same prompt with the requested notebook code |

Every policy uses the same seed, frozen continuation list, and exact readout rules. The gate comparison is a paired replay of the rule with analytically charged operations. The always-refine run supplies the same correction that either gate would use if it fired. Timings charge seed construction and native verification, the sentinel where used, and any selected policy's required refinement work. Rebuild timing measures its fresh prefill. The common evaluation reads are reported separately from construction time. Both options use locally available structured replacement values, and model loading is outside the timing interval.

## Native Qwen results

All five novel-code cases passed the clean recall and seed-admission gates. The seed failed on one of Norway's four held-out sentences and all four of Portugal's. Those two cases were the only ones that failed the sentinel. Every gated or ungated correction was selected before assessing the four held-out sentences.

| Policy | Refinement calls | Joint exact on held-out reads | Both old answers exact | Charged construction time |
| --- | ---: | ---: | ---: | ---: |
| Seed only | 0 | 15/20 | 17/20 | 115.7 s |
| Always refine | 5 | 20/20 | 20/20 | 274.6 s |
| Exact gate | 2 | 20/20 | 20/20 | 188.0 s |
| Margin gate | 4 | 20/20 | 20/20 | 245.9 s |
| Corrected-text rebuild | 0 | 19/20 | 19/20 | 2.26 s |

The exact gate recovered all five missed reads and used 32% less charged construction time than always refining. The added margin check spent two more calls without changing the outcome. The underlying native constructor remains much slower than rebuilding a prompt whose replacement is already available. These results cover five cases, with four related probes per case. The perfect sentinel classification in this small cohort does not establish a general skip guarantee.

## What a margin could certify

A large sentinel margin can justify skipping the edit only under a bound on transfer to the recipient continuation. If every token's original winning margin exceeds twice the maximum change in any single score, then no rival can overtake it. The Lean proof applies that argument to every token of a realized teacher-forced path and composes it with the greedy decoding proof. This experiment uses an empirical sentinel rule, with no verified score-error envelope across the held-out continuations.

## Controlled cross-check on trained hybrids

The Qwen test uses one sentinel sentence. A second experiment varies sentinel difficulty in the nine previously trained hybrid checkpoints. Each checkpoint gets 384 fresh episodes. An episode is admitted only if the original chart can read its old values and a bounded seed patch can change one target while keeping three old answers. All methods then use four separately drawn holdout charts with address noise of 0.65, 0.9, 1.25, and 1.60.

A repair fits the source chart and a hard sentinel, using a rank-one correction of norm at most 0.35 while protecting the other answers on both charts. We compare always trying that repair, gating it on an easy chart of noise 0.40, gating it on the hard chart of noise 1.25, and gating it on any hard-chart error or a target margin below 0.5. All corrections have the same source and hard-chart verification rule. A near-chart gate that fires therefore needs the hard-chart read as well. Call counts measure repair attempts, apart from sentinel reads.

### Hybrid results

Of 3,456 generated episodes, 3,453 passed clean recall. The two edit-trained groups admitted 2,235 seeds across their six checkpoints. The three recall-only checkpoints admitted none at the same seed dose. The table covers the 8,940 held-out reads from the admitted seeds.

| Repair policy | Calls | Joint exact | New joint successes | Lost joint successes |
| --- | ---: | ---: | ---: | ---: |
| Keep seed | 0 | 8,714 | 0 | 0 |
| Always refine | 2,235 | 8,769 | 55 | 0 |
| Easy sentinel | 18 | 8,728 | 14 | 0 |
| Hard sentinel | 61 | 8,751 | 37 | 0 |
| Hard sentinel plus margin | 117 | 8,765 | 51 | 0 |

Every policy preserved the same 8,891 held-out guard sets. The hard sentinel flagged 32 of 154 seeds that missed at least one held-out chart. The easy sentinel flagged 17. The margin gate recovered 51 of the 55 available repairs with 5.2% of the refinement calls. For comparison, uniform random selection of 117 cases would recover an expected 2.9 of those 55 repairs on these fixed outcomes. That comparison is an expectation derived from the paired data. The gate still pays for sentinel reads, and these synthetic call counts do not measure end-to-end native speed.

## Compute a query-ball certificate in the hybrid

For a fixed cache, an address change of norm at most ρ changes each attention score by at most `τρ||kᵢ − c||₂`, where τ is the attention temperature and c is the mean key. Subtracting the common key component leaves softmax unchanged. Exponentiating those limits yields a box of possible positive weights. The box contains all actual weight vectors induced by the query ball.

For a target-versus-rival contrast with one-hot values, each stored value contributes +1, −1, or 0. The smallest weighted contrast over the box takes the lower weight for every +1 and the upper weight for every −1. The remaining weights only change the denominator. Their upper endpoints minimize a positive numerator, while their lower endpoints minimize a negative one. This computes the exact relaxation optimum using class masses. The linear recurrent term separately loses at most `ρ||S[:,target] − S[:,rival]||₂`. Adding their weighted lower bounds gives a sufficient margin for every query in the specified ball. The independent weight relaxation and addition of bounds can both be conservative.

This certificate applies to a fixed stored state and a declared ball in query space. It does not map an arbitrary new text continuation into that ball. Tests compare the class-mass calculation to a brute-force corner search and check the resulting bounds against independently computed native readings at nearby queries.

In a separate fresh set of 1,152 hybrid episodes, 752 admitted a seed. We tested 12 random perturbation directions and one adverse recurrent-contrast direction per read at each radius. Across 156,416 native read probes, no measured margin fell below its bound with the declared 1e-6 numerical cushion.

| Query radius | All four reads certified | All sampled reads passed |
| --- | ---: | ---: |
| 0.05 | 711/752 | 732/752 |
| 0.10 | 647/752 | 706/752 |
| 0.20 | 354/752 | 611/752 |
| 0.35 | 3/752 | 307/752 |

The certificate supplies broad skip coverage for nearby queries. Its coverage falls quickly under stronger shifts, where the sufficient bound leaves many working cases unclassified.

## Reproduce

From the voxel replay directory, use the local Qwen3.5-0.8B Base checkpoint and a Python environment that can import the VisuaML backend.

```powershell
python tools/bench_prospective_factual_refinement.py $qwen evidence/local-s-attention-code-edit.json prospective.json
python tools/bench_hybrid_refinement_gate.py evidence/local-x6-hybrid.pt hybrid-gate.json
python tools/bench_hybrid_query_ball.py evidence/local-x6-hybrid.pt query-ball.json
lean proofs/GreedyAttentionPath.lean
```

[Native Qwen trials and policy receipts](../../visuaml-client/voxel-replay/evidence/local-prospective-factual-refinement.json) · [Hybrid measurements and indexed motifs](../../visuaml-client/voxel-replay/evidence/local-hybrid-refinement-gate.json) · [Hybrid query-ball verification](../../visuaml-client/voxel-replay/evidence/local-hybrid-query-ball.json)