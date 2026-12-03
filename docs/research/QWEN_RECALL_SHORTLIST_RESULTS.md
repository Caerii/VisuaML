# Cheap probes did not earn back candidate preparation cost

The [runner](../../visuaml-client/voxel-replay/tools/bench_qwen_recall_shortlist.py)
at `4636175` compares short first-token screening, a guard-aware screen,
and a two-rung halving-style policy against a fixed first group and a fixed
fallback. It uses eight Qwen 2B holdout facts in the shifted template. The
candidate pool comprises three groups with three candidate writes and a
native old baseline per group. All choices are made before an exhaustive
native audit. The fixed policy starts with the full matrices at three
doses. It does not need to prepare the other groups.

| Policy | Verified cases | Available successes missed | Charged total | Seconds per verified case |
| --- | ---: | ---: | ---: | ---: |
| Fixed first group | 3/8 | 0/3 | 81.67 s | 27.22 |
| Fixed with fallback | 3/8 | 0/3 | 124.24 s | 41.41 |
| Target-only short screen | 2/8 | 1/3 | 147.11 s | 73.55 |
| Guard-aware short screen | 2/8 | 1/3 | 152.56 s | 76.28 |
| Halving-style screen | 3/8 | 0/3 | 169.09 s | 56.36 |

The audit found at least one valid intervention for only India, Nepal,
and Morocco. The first fixed group included a passing write in all
three. Both short screens sent Nepal to a group with no passing write.
The longer direct-query rung corrected that decision but did not yield
a cost advantage. All policies except fixed with fallback verify one
native group. Their observed wall times differ. This is not a common
wall-clock-cap comparison.

Costs are sums of measured warmed-path stages, including actual
prefills, preparing the groups a policy required, batch concatenation,
short and longer probes as applicable, and exact verification of visited
groups. The independent audit of unvisited groups and model loading
are outside each policy's total. The candidate groups are reused from
a small donor-based intervention family and costs are estimated from
the same staged run, not separate live serving jobs. The aggregate
supports a negative result for screening after expensive preparation.
It favors measuring whether a cheaper response model can predict
before constructing and continuing every candidate.

[CUDA receipt](../../visuaml-client/voxel-replay/evidence/local-qwen-recall-shortlist-cuda.json).
