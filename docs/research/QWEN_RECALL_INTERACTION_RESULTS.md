# The gated head accounts for most of the measured recall interaction

The [fresh-fact experiment](QWEN_RECALL_FRESH_RESULTS.md) found that changing
query and gate together improved the new-code logit margin more than the two
changes did separately. The [frozen runner](../../visuaml-client/voxel-replay/tools/bench_qwen_recall_interaction.py)
at `5f4f794` measured how much of this difference was already present at the
output of layer 15 head 7. It reused the eight direct questions and their
position-matched completion cues. Each run intervened only at the final query
token and generated the rest of the code with ordinary inference.

Let the head output be $h_{ij}=g_j\odot r_i$, where $r_i$ is the attention
read produced by query choice $i$, and $g_j$ is the elementwise gate.
Indices 0 and 1 mean the direct question and the completion cue respectively.
The head-local factorial difference is

$$
X=h_{11}-h_{10}-h_{01}+h_{00}=(g_1-g_0)\odot(r_1-r_0).
$$

The identity holds in real arithmetic for this multiplication. The runner
formed $X$ from four measured bfloat16 head outputs in float32, then injected
it immediately before output projection. Define the additive output
$A=h_{10}+h_{01}-h_{00}$. The runner tested $A$, $h_{00}+X$, and
$A+X$ separately.

| Head output used for the direct question | Median new-vs-old first-token margin change | Exact two-token code |
| --- | ---: | ---: |
| Native direct question | 0 | 0/8 |
| Additive changes | +0.250 | 0/8 |
| Interaction added to the native output | +0.563 | 2/8 |
| Additive changes plus interaction | +0.750 | 5/8 |

All 32 native arm readouts matched the previous receipt. The reconstruction
$A+X$ matched all eight native joint scores and token sequences. The
interaction alone improved the margin for all eight records and produced the
full code for Mexico and Poland.

With the rest of the recipient fixed, let $f$ map a substituted head output
to its resulting new-code margin. The measured margin interaction separates
exactly into the effect of adding $X$ on top of $A$ and the residual
non-additivity on the additive path:

$$
f(h_{11})-f(h_{10})-f(h_{01})+f(h_{00})
=[f(h_{11})-f(A)]+[f(A)-f(h_{10})-f(h_{01})+f(h_{00})].
$$

The first term was positive in all eight records, with a median of +0.531
and a range of +0.250 to +1.188. The second ranged from −0.0625 to +0.0625.
This separates the observed head contribution from downstream
non-additivity for the specified intervention path. It does not establish
that downstream processing is generally linear. The injection can create
head activations the model would not produce naturally. The study reuses
the same checkpoint and records, depends on an answer-bearing cache, and
matches immediate code continuations. Transfer and retention remain open.

The [CUDA receipt](../../visuaml-client/voxel-replay/evidence/local-qwen-recall-interaction-cuda.json)
records outputs, margins, and head perturbation norms. Reproduce in the same
local CUDA Torch and locked Transformers environment as the fresh-fact run.
Pass the checkpoint, `evidence/local-s-attention-code-edit.json`,
`evidence/local-qwen-recall-fresh-cuda.json`, and an output path to
`tools/bench_qwen_recall_interaction.py --device cuda` from the replay directory.
