# Attention-aware query-ball bounds

The [protocol](ATTENTION_BOX_CERTIFICATE_PROTOCOL.md) and runner were committed as `d748429` before the replay. They compare two bounds on the identical three checkpoints, episodes, eight-write patches and sampled query directions used in the previous [query-ball experiment](QUERY_BALL_CERTIFICATE_RESULTS.md). Prior per-checkpoint eligibility, observed stability and old-bound coverage reproduced exactly.

| Query radius | Initially correct protected reads | Sampled answer preserved | Previous bound | Attention-logit box bound | Union of both bounds |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 13,824 | 13,767 | 13,767 | 13,767 | 13,767 |
| 0.02 | 13,824 | 13,767 | 13,706 | 13,741 | 13,741 |
| 0.10 | 13,824 | 13,763 | 11,299 | 13,387 | 13,387 |
| 0.25 | 13,824 | 13,729 | 25 | 9,223 | 9,223 |
| 0.50 | 13,824 | 13,576 | 0 | 29 | 29 |

At radius 0.25, box-bound coverage was 3,131, 3,052 and 3,040 across the three checkpoints, versus 12, 7 and 6 for the previous bound. The union and box coverage happened to agree on this sample; no claim of universal dominance follows. There were no sampled false certifications or observed pairwise bound violations. The prior aggregate counts reproduced exactly, and the maximum recorded positive bound violation was zero. Only one random direction per read was tested; the exact-arithmetic argument covers the whole ball under its assumptions.

The improvement comes from using the current attention distribution. Instead of assuming every stored record can exert the same worst-case influence, the method bounds each attention logit over the query ball and minimizes the winner-versus-rival attention contribution over the resulting box. The box allows combinations of logit changes that no single query may achieve, making it conservative. The proof uses the fact that bank values are one-hot, so their pairwise differences are -1, 0 or 1. An exhaustive test checked the box minimization against every corner for all 81 value patterns with four records; another checked sampled model margins.

This is a post-hoc comparison on the same synthetic sample that exposed the earlier bound's weakness, not independent confirmation. It assumes fixed bank addresses and facts, fixed post-edit recurrent state, and no downstream computation. The box uses float64 but the model executes in float32; the 1e-4 slack is an empirical precaution, not a rigorous rounding guarantee. The checks do not show that the updated facts are correct, bound full transformer behavior, or establish a runtime advantage. At radius 0.5, the bound remains nearly vacuous.

Reproduce from `visuaml-client/voxel-replay` using `python -m unittest discover -s tools -p test_attention_box_certificates.py` and `python tools/bench_attention_box_certificates.py evidence/local-x6-hybrid.pt evidence/local-query-ball-certificates.json <output>`. The [receipt](../../visuaml-client/voxel-replay/evidence/local-attention-box-certificates.json) contains per-checkpoint counts and input hashes.
