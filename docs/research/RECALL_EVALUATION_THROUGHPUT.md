# Grouped screening and exact early-exit verification

The [benchmark](../../visuaml-client/voxel-replay/tools/bench_qwen_recall_evaluation.py)
at `70dda31` replays eight Qwen 2B facts across the two
[matched distractor orders](QWEN2B_DISTRACTOR_ORDER_RESULTS.md). In each
case four staged cache policies receive two new-code probes and two
old-answer guards. Timers start with the candidate cache available,
synchronize CUDA, and include cache cloning, token decoding, and score
materialization. The run warms both paths before timing, alternates their
order, and excludes checkpoint loading, prefix replay, and proposal
construction from the measured scope.

| Evaluation path | Total for 16 cases | Median time per case |
| --- | ---: | ---: |
| Exhaustive native, one batch per probe | 70.97 s | 4.23 s |
| Grouped screening | 44.86 s | 2.60 s |
| Original-shape early-exit verification | 70.01 s | 4.46 s |

The [grouped evaluator](../../visuaml-client/voxel-replay/tools/qwen_probe_batch.py)
puts independent probes of the same query length and answer length in one
GPU batch. It never pads recurrent state. It recovered the exhaustive
decision on all 16 cases and was **1.58× faster** by total time. Of the
256 policy-by-probe readouts, 38 differed in a numeric or token field;
two differed in exact correctness. Both were India under AB with the
attention-only candidate, where the completion and direct question
switched around a first-token tie. The maximum margin difference was
0.125 logits. Grouped results are therefore useful for screening, with
original-shape verification for publication.

The early-exit verifier runs the direct question first, keeps the original
four-row batch shape, and skips unneeded remaining probes only when no
candidate survives or the baseline guard was already wrong. It matched
exhaustive native acceptance on all 16 cases, skipping just **2 of 64**
probe calls. Its guard baseline was already available from native reads.
Here most candidates require most probes. The benchmark shows no
substantial verification time gain and does not establish a speedup for
the combination of grouped screening and native publication. A useful
end-to-end test must show screening lets us verify fewer candidate
groups or spend fewer native calls per verified success.

The [CUDA receipt](../../visuaml-client/voxel-replay/evidence/local-qwen-recall-evaluation-cuda.json)
contains per-case timings, output changes, and candidates accepted.
Use the same local CUDA Torch and locked Transformers environment. Pass
the local 2B checkpoint, `evidence/local-qwen2b-distractor-order-cuda.json`,
and an output path to `tools/bench_qwen_recall_evaluation.py --device cuda`
from the replay directory.
