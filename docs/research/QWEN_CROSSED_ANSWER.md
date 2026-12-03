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

[Experiment](../../visuaml-client/voxel-replay/tools/bench_qwen_crossed_answer.py) ·
[Overlap measurement](../../visuaml-client/voxel-replay/tools/measure_qwen_basis_overlap.py) ·
[Summary](../../visuaml-client/voxel-replay/tools/summarize_qwen_crossed_answer.py)
