# Query movement: valid bound becomes conservative

The [protocol and runner](QUERY_BALL_CERTIFICATE_PROTOCOL.md) were committed as `239a0c9` before the local run. Eight sequential writes were applied to each of three synthetic cross-context checkpoints. The table pools fresh episodes and initially correct, untouched reads. The same query direction is used at every radius within a read.

| Query movement radius | Eligible reads | Correct with moved query, no edit | Edited answer preserved | Old-query check claims preserved | Old-query claims wrong | Ball bound certifies | Ball certificates wrong |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 13,824 | 13,824 | 13,767 | 13,767 | 0 | 13,767 | 0 |
| 0.02 | 13,824 | 13,824 | 13,767 | 13,767 | 1 | 13,706 | 0 |
| 0.10 | 13,824 | 13,824 | 13,763 | 13,767 | 9 | 11,299 | 0 |
| 0.25 | 13,824 | 13,824 | 13,729 | 13,767 | 44 | 25 | 0 |
| 0.50 | 13,824 | 13,810 | 13,576 | 13,767 | 202 | 0 | 0 |

The naive check is deliberately invalid for a moved query: it asserts that an original post-edit winner remains fixed without accounting for query movement. Some newly correct reads balance newly incorrect ones, so its false-positive count need not equal the difference between the two totals. At radius 0.25, per-checkpoint naive false positives were 10, 22 and 12; the ball bound certified 12, 7 and 6 reads respectively.

The analytical bound accounts for both the softmax attention bank and the recurrent read, and applies to every query in the stated Euclidean ball under the fixed-bank assumptions. The empirical evaluation samples one direction per read, not every point in that ball. No sampled margin inequality or bound-certified winner was violated; native read parity was exact at recorded precision, the maximum radius rounding excess was 5.96e-8, and no positive margin-bound excess was recorded. The 1e-4 numerical slack is not interval arithmetic or a proof about floating-point execution.

The result is a tradeoff, not an all-purpose solution: at radius 0.1 the bound retains substantial coverage, but at 0.25 it becomes nearly vacuous even though most sampled answers remain stable. It says nothing about a changing attention bank, a natural distribution of query changes, downstream network layers, correctness of newly written facts, or arbitrary transformers. The data come from a synthetic generator using the same three trained model checkpoints studied earlier.

Reproduce from `visuaml-client/voxel-replay` with `python -m unittest discover -s tools -p test_query_ball_certificates.py` and `python tools/bench_query_ball_certificates.py evidence/local-x6-hybrid.pt <output>`. The [receipt](../../visuaml-client/voxel-replay/evidence/local-query-ball-certificates.json) records per-seed counts and numerical checks.
