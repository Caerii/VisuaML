# Can cache write directions transfer between archive contexts?

The [archive identity experiment](QWEN_ARCHIVE_IDENTITY.md) found that
separate archive and notebook codes reduced response conflict and
improved ordinary rank-two reconstruction on one Qwen checkpoint. This
follow-up asks how much the choice of cache write basis explains that
result and whether fitting both answer tokens improves the edit.

## Controls and interventions

Twelve fixed fact tuples each have a shared-code and a distinct-code
transcript. Before exposing any cache edits, original and corrected
transcripts must each generate the expected notebook and archive codes
on both wordings. A case enters the exchange only if its windows match
and the shared and distinct transcripts differ at exactly two archive
token positions. Each recipient is scored only when its controls pass.
The paired comparison includes cases where both recipients qualify.

Both archive conditions use the lower of the two donor reconstruction
norms as their cap. Own reconstruction uses the recipient's rank-two
space. Crossed reconstruction projects the recipient's donor difference
onto the other transcript's space and rescales to the common cap.
Direct transfer copies the other transcript's direction at that cap.
Crossed reconstruction can refit coefficients for the recipient.
Direct transfer keeps the donor coefficients, but the common cap
still uses both donor reconstructions.

Local refinement starts at the relevant reconstruction and estimates four
response rows, one per intended token in the notebook and archive codes.
Both fitting variants protect the two archive tokens. The first-token
variant fits the first notebook row. The whole-answer variant fits both
notebook rows. Each checks three steps from the same bounded local
proposal and can keep its starting point. Finite-difference probe offsets
can extend outside the deployment ball. Every candidate used for
verification is projected inside the cap.

When scoring token two, the model receives the intended first token.
Positive greedy margins at all positions imply exact generation under
the same numerical execution. The first margin makes the first forced
prefix agree with greedy decoding, and induction gives the remaining
prefixes. Batched local checks can differ numerically from final native
decoding. Final acceptance uses unforced, single-candidate generation
on both wordings. Only the canonical cues enter the fit.
[Lean greedy-path proof](../../visuaml-client/voxel-replay/proofs/GreedyAttentionPath.lean)

## Factorized overlap

Write spaces have the form $U A V$ with orthonormal columns in $U$
and orthonormal rows in $V$. Projection from space $s$ to space $t$
maps edit coordinates as

$$
A \mapsto (U_t^\mathsf{T}U_s) A (V_sV_t^\mathsf{T}).
$$

In row-major vectorization this map is the Kronecker product of the
position overlap and the transposed feature overlap. Taking a singular
value decomposition of each factor shows that the singular values of
the write-space overlap are all pairwise products of the factor singular
values. This gives the best and worst retained fractions of edit norm
under projection. The direction-specific retention can also be computed
from the small coordinate matrix directly. These are geometric
quantities. Recall depends on the receiver's readout of the surviving
directions and is measured by native decoding.

For aligned cache coordinates, the terms can be separated explicitly.
Let $J_s$ and $J_t$ map local writes to the same response measurements in
the two transcripts, let $P_t$ project onto the recipient write space,
and take $w$ in the source space. Then

$$
\|J_tP_t w - J_s w\|
\leq \|J_t\|\|(I-P_t)w\|+\|(J_t-J_s)w\|.
$$

The overlap spectrum bounds the first error. The second reflects a
change in how the model reads the same write. Native finite edits
also introduce a linearization error. This separates three measurements
needed to turn overlap into a reliable transfer rule.

The fixed-point square-energy bounds for diagonalized factors were
checked in Lean. The Python overlap test separately constructs the
matrix write spaces and compares their singular values with the
factorized products.
[Lean energy proof](../../visuaml-client/voxel-replay/proofs/WriteBasisEnergy.lean)

## Architecture screening

The same clean controls were run on local GPT-2 using the exact
contextualized wording variant used for 0.8B. One shared-code case
and zero distinct-code cases qualified out of twelve on CPU.
The zero-shot assay therefore supplies no eligible paired GPT-2
intervention case. Adding two examples of retrieving different codes
yielded zero qualified cases in either archive condition.
[Zero-shot GPT-2 receipt](../../visuaml-client/voxel-replay/evidence/local-gpt2-crossed-answer-controls-cpu.json) ·
[Demonstrated GPT-2 receipt](../../visuaml-client/voxel-replay/evidence/local-gpt2-crossed-answer-demonstrated-cpu.json)

Qwen2.5-0.5B failed the original token-alignment gate in every case.
Appending a cue can replace the transcript's final punctuation token
with a punctuation-plus-newline token. Full-prompt CPU generation
qualified nine shared and seven distinct controls. The portable port
therefore caches only the stable common prefix and replays a
cue-specific tail. It ensures the edited window ends before that split
and checks that shared and distinct prompts preserve token positions.
The stable-tail replay moved the cache boundary back one token in
each of the 24 transcript variants. It aligned all twelve pairs and
reproduced the full-prompt token outputs and exactness on all
**192** clean readbacks on CPU.
[Strict-alignment receipt](../../visuaml-client/voxel-replay/evidence/local-qwen25-0.5B-crossed-answer-controls-cpu.json) ·
[Full-prompt control receipt](../../visuaml-client/voxel-replay/evidence/local-qwen25-0.5B-crossed-answer-full-prompt-cpu.json) ·
[Stable-tail control receipt](../../visuaml-client/voxel-replay/evidence/local-qwen25-0.5B-crossed-answer-stable-tail-cpu.json)

## Qwen3.5-0.8B Base

Eleven shared-code and nine distinct-code recipients met all clean
controls. Nine paired records met controls and token alignment under
both conditions.

| Edit | Shared, all 11 | Shared, paired 9 | Distinct, paired 9 |
| --- | ---: | ---: | ---: |
| Own reconstruction | 4 | 3 | 9 |
| Own basis, first-token fit | 4 | 3 | 9 |
| Own basis, whole-answer fit | 4 | 3 | 9 |
| Crossed reconstruction | 3 | 3 | 2 |
| Crossed basis, whole-answer fit | 4 | 3 | 8 |
| Direct transfer | 1 | 0 | 7 |

Distinct-code recall supported transfer in one direction. Carrying the
shared-context write directly into the distinct context passed seven
cases. Copying the distinct-context direction back into the shared
context passed none of the nine paired cases. This asymmetry occurs
under the symmetric norm cap. Fitting the recipient donor difference
in the other basis passed only two distinct cases. A bounded
whole-answer refinement in that basis recovered six failures and lost
no passes. The same refinement in the own basis preserved its original
successes.

In the crossed first-token ablation, the two fits started from identical
coefficients, and their measured response rows and starting margins
matched exactly. First-token fitting passed **7/9** distinct cases.
Whole-answer fitting passed **8/9**. It gained Ghana and Senegal and
lost Zambia. Most of the gain over crossed reconstruction therefore
occurs even when fitting one notebook token, with the second token
changing the result in three cases.

The median position-axis cosines were **1.000** and **0.995**, while
feature-axis medians were **0.893** and **0.746** across the eleven
measured record pairs. Position geometry transfers almost unchanged
in this fixture. More of the loss of geometric overlap occurs on the
feature side. The direct transfers that passed and failed had overlapping
retention magnitudes, so this overlap measure alone cannot separate them
in this cohort.
[Crossed objective ablation and overlap receipt](../../visuaml-client/voxel-replay/evidence/local-qwen-crossed-first-0.8B-cuda.json)

The run also made 42 repeat native verifications at exactly identical
coefficients in the same basis and recipient. Every readback matched.
The individual timed duplicate calls summed to **229 of 658 seconds**
of native verification. The updated runner reuses a verification only
for identical coefficients within the same recipient and basis.
[0.8B CUDA receipt](../../visuaml-client/voxel-replay/evidence/local-qwen-crossed-answer-0.8B-cuda.json)

## Qwen3.5-2B Base

All twelve pairs could be encoded. The canonical clean controls passed
on seven shared-code and four distinct-code cases. The independent
wording controls passed on zero, leaving no eligible edit recipients.
The previously qualified wording did not carry to these new fact
pairs under the stricter control requiring archive recall on both
original and corrected text.
[2B CUDA receipt](../../visuaml-client/voxel-replay/evidence/local-qwen-crossed-answer-2B-cuda.json)

## Qwen2.5-0.5B full attention

The stable-tail CUDA run qualified the same nine shared-code and seven
distinct-code controls as CPU. Six fact tuples qualified in both archive
conditions.

| Edit | Shared, all 9 | Shared, paired 6 | Distinct, all 7 |
| --- | ---: | ---: | ---: |
| Own reconstruction | 8 | 5 | 7 |
| Own basis, first-token fit | 8 | 5 | 7 |
| Own basis, whole-answer fit | 8 | 5 | 7 |
| Crossed reconstruction | 3 | 2 | 1 |
| Crossed basis, whole-answer fit | 4 | 2 | 1 |
| Direct transfer | 3 | 2 | 0 |

Native rank-two edits in the recipient's own basis worked on the
distinct-code records in both model architectures. Direct transfer into
the distinct context passed **7/9** on Qwen3.5-0.8B and **0/7** on
Qwen2.5-0.5B. Whole-answer refinement in the crossed basis produced
**8/9** and **1/7** respectively. The same intervention procedure thus
travels further than the direction or the local fitting improvement.
These checkpoints vary in width, architecture, and pretraining. The
comparison does not isolate the cause of the transfer difference.

Five pairs qualified on both checkpoints. On those same pairs,
Qwen2.5 retained a median **0.832** of the shared donor direction
under orthogonal projection into the distinct space. Qwen3.5-0.8B
retained **0.789**. Direct native transfer passed **0/5** and **3/5**,
respectively. Across all ten Qwen2.5 pairs with edits, median position
cosines were **1.000** and **0.999**, and feature cosines were
**0.921** and **0.797**. Larger geometric overlap accompanied poorer
behavioral transfer. The response and finite-edit terms of the transfer
bound need separate measurements.
[Qwen2.5 overlap receipt](../../visuaml-client/voxel-replay/evidence/local-qwen25-0.5B-crossed-overlap-cuda.json)

The memoized verifier reused **38 of 96** candidate readbacks. Each
reuse was within one recipient, one basis, and identical coefficients.
Each omitted readback would otherwise run all four greedy queries.
[Qwen2.5 CUDA intervention receipt](../../visuaml-client/voxel-replay/evidence/local-qwen25-0.5B-crossed-answer-cuda.json)

## Next comparison

Measure source and recipient responses to the identical write in
matched coordinates. Estimate target and archive changes at both
answer positions before committing to a full write. On new qualified
pairs, compare an overlap-only selector with a response-aware selector,
always reconstructing in the recipient basis, and direct transfer.
Charge the extra probes and any fallback against verified complete
recall. This tests whether measuring the recipient response earns
back its cost.

## Reproduction

Use the local CUDA Torch and locked Transformers setup from the
[rank-two run](QWEN_RESPONSE_RANK_RESULTS.md). The hybrid Qwen runner
was frozen at \`b915973\`. It takes a checkpoint, a scoped qualified
wording receipt, and an output path. The first-token ablation takes
that run's output in place of the wording receipt. The full-attention
runner takes a checkpoint and output path, and requalifies the
stable-tail controls before fitting.

[Experiment](../../visuaml-client/voxel-replay/tools/bench_qwen_crossed_answer.py) ·
[Overlap measurement](../../visuaml-client/voxel-replay/tools/measure_qwen_basis_overlap.py) ·
[Full-attention runner](../../visuaml-client/voxel-replay/tools/bench_stable_archive_answer.py) ·
[Summary](../../visuaml-client/voxel-replay/tools/summarize_qwen_crossed_answer.py)
