# A position basis transfers across Qwen 3.5 checkpoints

The [frozen runner](../../visuaml-client/voxel-replay/tools/bench_qwen_position_basis_transfer.py)
at `940527e` refits the 2B position basis using the same training
examples as the [shared-basis study](QWEN2B_SHARED_WRITE_BASIS_RESULTS.md).
It verifies the reproduced source spectrum and applies the leading
position directions directly to the 0.8B checkpoint. The 0.8B model
supplies its own donor differences and coefficients. No source feature
vectors are copied across checkpoints. The target-native basis uses the
same eight training examples, and the eight evaluation facts are held out
from both fits. These facts were evaluated previously on the source model,
and they retain the same token template and tokenizer.

| 0.8B cache write | Exact completion | Exact direct question | Both guards exact | All four exact | Median squared norm retained |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unedited | 0/8 | 0/8 | 2/8 | 0/8 | 0% |
| Full window | 8/8 | 3/8 | 3/8 | 1/8 | 100% |
| Per-fact rank four | 8/8 | 2/8 | 4/8 | 1/8 | 95% |
| 2B position rank two | 7/8 | 1/8 | 2/8 | 0/8 | 76% |
| 0.8B position rank two | 7/8 | 1/8 | 3/8 | 0/8 | 76% |
| 2B position rank four | 8/8 | 2/8 | 3/8 | 0/8 | 95% |
| 0.8B position rank four | 8/8 | 2/8 | 4/8 | 2/8 | 95% |
| Random position rank four | 1/8 | 0/8 | 3/8 | 0/8 | 68% |
| Rebuild from corrected text | 8/8 | 1/8 | 2/8 | 0/8 | — |

The cosine of each principal angle is a singular value of the overlap
matrix between the two orthonormal bases. The four cosines were 0.999996,
0.999989, 0.999935, and 0.972103. The largest principal angle was about
13.57 degrees. At rank two the cosines were 0.999899 and 0.995985. This
shows close alignment of the learned position subspaces, independent of
the particular choice of signs or basis coordinates.

Both learned rank-four writes recovered every completion. They each
recovered two direct answers, sharing Colombia and differing on Argentina
and Ukraine. The transferred basis preserved all ten initially correct
individual guard answers. It recovered one additional country answer,
while the target-native basis recovered two. The transferred basis did
not pass all four probes on a single test case. Both-guard counts have a
low unedited baseline, so an absolute guard failure should not be
attributed to the write without checking its paired unedited read.

The evidence supports transfer of a positional compression basis between
two related Qwen checkpoints under one template. It does not establish
that a transferred basis preserves combined behavior, that it detects the
same circuit by itself, or that it transfers across architectures. Both
methods use target-specific answer-bearing donor differences, reconstruct
dense writes, and score immediate exact continuations. No inference or
storage speedup was measured.

The [CUDA receipt](../../visuaml-client/voxel-replay/evidence/local-qwen-position-basis-transfer-cuda.json)
contains the case results, spectra, principal angles, and fit times. In the
same CUDA Torch and locked Transformers environment, run
`tools/bench_qwen_position_basis_transfer.py <2B checkpoint> <0.8B checkpoint> evidence/local-qwen2b-shared-write-basis-cuda.json <output> --device cuda`
from the replay directory.
