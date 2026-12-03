# Composing memory-write protection checks

The [protocol](MULTIWRITE_CERTIFICATE_PROTOCOL.md) was committed as `92fb13c`; `f76f4b4` corrected the runner to report maximum numerical error across all checkpoints before the recorded rerun. Three trained synthetic hybrid checkpoints received fresh, seeded 14-record episodes. We measured untouched recipient-context reads that were correct before the writes.

| Sequential writes | Initially correct protected reads | Still correct | Sum of individual ranges | Range after summing effects | Rival-specific signed check |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 29,939 | 29,926 | 29,562 | 29,562 | 29,926 |
| 2 | 27,639 | 27,618 | 25,158 | 26,919 | 27,618 |
| 4 | 23,034 | 22,999 | 10,797 | 21,754 | 22,999 |
| 8 | 13,823 | 13,764 | 240 | 12,290 | 13,764 |

The last three columns count reads certified with a 1e-4 slack. None of these checks certified a changed winner in the recorded run. No ordering violations occurred. The aggregate-range advantage at eight writes appeared in every checkpoint: 4,088 versus 83; 4,075 versus 74; and 4,127 versus 83. Counts across write lengths use different, shrinking protected sets and cannot be interpreted as a fixed-set forgetting curve.

The distinction follows from a simple exact-arithmetic inequality. Each write's score-change vector is known for a fixed query. The range of their sum is at most the sum of their ranges. Opposite-signed effects can cancel, so summing worst-case bounds can become much looser than bounding the net effect. The rival-specific calculation retains the net signed difference for every class; in this fixed-read model it is mathematically equivalent to checking the final winner, so its coverage is a diagnostic ceiling rather than a free improvement or general-purpose safety certificate.

The independently rebuilt patches matched exactly; the maximum absolute difference between predicted and executed score changes was 5.73e-6 across all seeds. This numerical check and 1e-4 slack are not rigorous interval bounds. The argument assumes fixed recipient addresses, fixed attention and read scale, additive recurrent writes, all class scores, and no downstream nonlinear computation. It does not certify the new answers, future changing queries, general transformers, arbitrary learning, or latency savings. The fresh episodes come from the same synthetic generator and the same trained checkpoint family as earlier studies.

Run from `visuaml-client/voxel-replay` with `python -m unittest discover -s tools -p test_multiwrite_certificates.py` and `python tools/bench_multiwrite_certificates.py evidence/local-x6-hybrid.pt <output>`. The [receipt](../../visuaml-client/voxel-replay/evidence/local-multiwrite-certificates.json) contains checkpoint hashes, seeds, per-checkpoint counts, and numerical checks.
