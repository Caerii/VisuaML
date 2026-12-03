# Correct continuation guards at the actual edit

A read program can make a rank-one memory edit's effect on a head exact
for fixed incoming operands. The rest of Qwen still computes a nonlinear
response to those changes. This experiment compares two ways to reduce
downstream drift. The first adds continuation positions to the original
linear guard. The second measures the residual after the edit and
corrects it.

## Matched budget throughout the search

Each case starts with the same key direction, which protects three local
reads and changes the target read. The value factor is constrained to
have unit norm and a fixed cosine with a selected reference vector.
Those two equalities fix both the rank-one edit's norm and the scalar
target response. The feasible cosine is selected from the clean
multi-position Jacobian before testing any edit. All methods use the same
shared preference to choose among feasible directions.

A correction projects the measured logit-margin Jacobian into the
tangent space of that constrained sphere. It solves for a bounded step
against the **signed native residual**, then restores the unit norm and
reference projection before asking the model to evaluate candidates.
The Lean lemma checks the orthogonal-coordinate identity behind the
matched budget. Each candidate's dose and target response are also checked
against the actual recurrent reads.

## Experiment

The experiment used three new prompts per Qwen3.5 Base checkpoint. The
edit was injected into layer 8 head 7 after token 24, with a target read
after token 32. The fitted objectives were the clean winner's margins
over its two closest rivals at each fitted output position. Following
the 32-token prompt, all arms received the same four reference tokens
from the source text. The first-token guard uses only the first of those
prediction positions. The static multi-position guard uses the first
three. The final two positions are evaluated separately.

Both correction variants start at the same static multi-position edit
and use the same measured residual from that edit. The stale variant
uses clean gradients. The refreshed variant recomputes the gradients at
the actual edit. Each variant tests three step sizes and accepts the one
that most reduces fitted margin drift, with the incumbent available if
none improves. Later-position scores have no role in acceptance. Model
reads are checked against the compiled read program. All continuation
results are conditional on the forced reference tokens.

## Results

| Method | Median fitted margin RMS | Median held-out margin RMS | Median held-out total variation |
|---|---:|---:|---:|
| Static first-token guard | 0.516 | 0.583 | 0.139 |
| Static three-position guard | 0.460 | 0.585 | 0.135 |
| Native residual correction with clean gradients | 0.219 | 0.543 | 0.127 |
| Native residual correction with refreshed gradients | 0.084 | 0.524 | 0.124 |

All six cases admitted both corrections. Refreshing gradients lowered
fitted drift relative to using clean gradients in all six cases, using
the same number of candidate evaluations. It also lowered held-out
margin RMS relative to the stale correction in all six. Compared with
the static three-position guard, the refreshed correction improved
held-out margin RMS in five of six cases and held-out total variation
in four. One case worsened on the held-out margins even as its fitted
margins improved. The median fitted reduction relative to the static
three-position guard was larger than the median held-out reduction.

At the finite edit, the pulled-back Jacobian changed by **70.6–112.7%**
of its clean Frobenius norm across cases. The stored native edit norm
and realized target scalar differed from their planned values by less
than `1.72e-9` across all tested candidates. The largest protected-read
change was `4.06e-9`, and the largest compiled read discrepancy was
`1.10e-9`. These checks distinguish far-end logit drift from a change in
the edit budget or local read response.

On the local CPU, the median edited-state adjoint took 8.85 seconds
including its model forward. Native verification of the shared candidate
batch took another 9.57 seconds in the median. The stale and refreshed
variants have equal proposal counts, and the refreshed variant spends
additional downstream differentiation to obtain its new Jacobian.

## Reproduce

Run from `visuaml-client/voxel-replay` with the locked research
environment and the two local Qwen3.5 Base checkpoint snapshots.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:HF_HUB_OFFLINE = '1'
uv run --project ../.. --locked --group research python tools/bench_qwen_guard_refinement.py <snapshot-path> <output.json>
lean proofs/DeltaReadProgram.lean
```

[0.8B receipt](../../visuaml-client/voxel-replay/evidence/local-qwen-guard-refinement-08b.json) ·
[2B receipt](../../visuaml-client/voxel-replay/evidence/local-qwen-guard-refinement-2b.json) ·
[Fixed-stream downstream guard results](QWEN_DELTA_DOWNSTREAM_GUARDS.md)
