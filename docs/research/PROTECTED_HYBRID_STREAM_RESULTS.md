# Protected-address writes on repeated fast-weight streams

The [protocol](PROTECTED_HYBRID_STREAM_PROTOCOL.md) and runner were committed as `331eca7` before this local experiment. We used the existing minimum-norm protected-read solver to propose recurrent fast-weight updates, then applied the same candidate verification and rebuild fallback as the existing rank-one method. The run used 72 fresh synthetic streams across three previously trained hybrid checkpoints, with eight updates per stream and three held-out read contexts per update.

| Policy | Correct complete held-out reads | Verification field reads | Full prefills | Local policy time |
| --- | ---: | ---: | ---: | ---: |
| Existing rank-one repair and fallback | 1,602/1,728 | 31,164 | 103 | 1.38 s |
| Protected-address repair and fallback | 1,556/1,728 | 45,808 | 319 | 2.21 s |
| Rebuild every update | 1,709/1,728 | 0 | 648 | 1.92 s |
| Exact versioned lookup | 1,728/1,728 | 0 | 0 | 0.56 s |

The proposed advantage **failed**: the protected solver had fewer correct held-out reads and more verification work than the existing method. The direction held for each checkpoint: protected versus rank-one joint reads were 509 versus 530, 510 versus 527, and 537 versus 545 out of 576. The protected method committed 329 candidate writes and fell back 247 times; the existing method committed 545 and fell back 31 times. Its maximum observed protected source-read change was 5.93e-8, within the 1e-5 check, demonstrating that the fixed-source constraint worked even though held-out behavior did not improve.

The comparison holds the per-candidate norm caps and behavioral verification fixed, but the proposal algorithms differ. Strictly protecting all 13 other source addresses can make a useful target change costly or unavailable within a cap; these observations do not isolate exactly why individual candidates failed. The store and generated fixtures were prepared before timed policy work, and timings are local CPU measurements rather than end-to-end service costs. Exact lookup has the structured authoritative record, which the neural policies also use for verification and reconstruction.

This is a synthetic hybrid-memory result with existing trained checkpoints, not a native language-model edit, autonomous program, or proof about all fast-weight architectures. It illustrates a central limitation: an exact guarantee for a fixed set of reads is not the same as preserving behavior on changed contexts.

The first two launch attempts failed before the experiment because separate Python environments lacked either Wasmtime or the required Qwen3.5-capable Transformers. The recorded run and tests used the new [locked uv research environment](UV_RESEARCH_ENVIRONMENT.md), without changing the existing `.venv`. The [receipt](../../visuaml-client/voxel-replay/evidence/local-protected-hybrid-stream.json) contains all policy and per-checkpoint counts, hashes and versions.
