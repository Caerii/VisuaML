# Joint query and attention-bank movement

The [protocol](JOINT_QUERY_BANK_PROTOCOL.md) and runner were committed as `77c19d4` before the CPU run. We used fresh synthetic episodes from the same generator and three existing checkpoints. Each condition contains 4,607 untouched reads that the clean model originally answered correctly. The recurrent matrix and stored values remained fixed while queries and attention-bank addresses moved.

| Query radius | Bank radius | Random answer preserved | Search answer preserved | Fixed-bank bound certified | Fixed-bank false claims | Joint bound certified | Joint false claims |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.10 | 0 | 4,579 | 4,522 | 4,432 | 0 | 4,432 | 0 |
| 0.10 | 0.10 | 4,581 | 4,476 | 4,432 | 0 | 4,241 | 0 |
| 0.10 | 0.30 | 4,582 | 4,292 | 4,432 | 141 | 3,291 | 0 |
| 0.25 | 0 | 4,572 | 4,178 | 3,112 | 0 | 3,112 | 0 |
| 0.25 | 0.10 | 4,573 | 3,994 | 3,112 | 0 | 2,172 | 0 |
| 0.25 | 0.30 | 4,571 | 3,427 | 3,112 | 25 | 266 | 0 |

The predeclared descriptive check passed: at bank radius 0.1 the joint bound had nonzero coverage at both query radii, with no observed false certificates. At bank radius zero, the new bound reduced to the prior one within 3.56e-15 in its float64 calculation. Maximum observed query and bank radius rounding excesses were 5.97e-8 and 8.95e-8; no sampled positive margin-bound violation was recorded. The test used a 1e-6 radius cushion and 1e-4 certification slack, not rigorous floating-point interval arithmetic.

The fixed-bank method is intentionally applied outside its assumptions in the movement rows. At the larger bank radius it incorrectly certified some reads the joint search changed. The joint method incorporates a simple dot-product perturbation inequality and its coverage drops as the allowed movement grows. Its exact-arithmetic claim covers all simultaneous changes within the specified independent balls, under the stated fixed-value and fixed-recurrent-state assumptions.

The search optimizes one bank shared among each batch's queries and individual query changes, retaining each read's worst observed margin. It is not an exhaustive search, and counts are dependent. A moving bank here is an isolated intervention: the experiment does not update stored facts or reconstruct recurrent memory from the moved addresses. It does not establish guarantees for naturally evolving transformer attention, downstream layers, task correctness or general continual learning. The episodes are fresh draws but the architecture and trained checkpoints are not new.

Reproduce from `visuaml-client/voxel-replay` with `python -m unittest discover -s tools -p test_joint_query_bank_certificate.py` and `python tools/bench_joint_query_bank_certificate.py evidence/local-x6-hybrid.pt <output>`. The [receipt](../../visuaml-client/voxel-replay/evidence/local-joint-query-bank-certificate.json) contains per-checkpoint counts, source hashes and numerical checks.
