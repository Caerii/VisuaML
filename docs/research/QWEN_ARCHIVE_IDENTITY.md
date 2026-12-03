# What makes a notebook edit interfere with archive recall?

The [previous rank-two experiment](QWEN_RESPONSE_RANK_RESULTS.md) found
nearly opposite local responses for the new notebook and old archive
answers. The original archive and notebook contained the same code. The
fitted margins also used the same token pair in reverse. This experiment
changes archive identity and the choice of competing token separately.

## Design

- **Archive identity.** For each of eight notebook updates, compare the
  original shared code with a distinct code in the archive. Both variants
  use the same entity, notebook update, and distractor. A tokenizer check
  on both checkpoints found exactly two changed archive tokens and
  identical notebook and distractor positions in every pair.
- **Competing token.** The fixed notebook margin compares the new code
  with the old notebook code. Its archive margin compares the real
  archive code with the new notebook code. The frozen alternative uses
  the strongest non-answer token at each cue on the original transcript.
  Both margin definitions are measured on the same perturbed forward
  passes. Agreement between the rivals in a case limits what that case
  can teach about rival selection.
- **Write and verify.** Build a rank-two donor basis for each transcript.
  Compare reconstruction with the largest linear target gain at the same
  norm cap, using either rival definition. The archive can lose margin
  down to a half-logit buffer. If it starts below that buffer, its modelled
  margin may only stay level or increase. Verification uses real greedy
  code tokens. Both canonical cues and the previously qualified wording
  pair have to pass for a joint success.

The behavioral denominator includes all attempts and separately reports
cases where original text answers both versions of both cues and
corrected text answers both notebook cues. This distinguishes an editor
failure from an original control that did not know what to recall.
Geometry uses all aligned pairs and measures first-token response rows.
The null-gain fraction is the target gain possible without changing the
fitted archive margin, divided by the unrestricted target gain. The
ratio removes the uniform dose scale. Each transcript still has its own
donor basis, so changing archive identity can alter the available write
directions as well as their downstream responses.

The companion reader intervention holds the pre-normalization query,
gate, or both at their zero-edit values on the final cue token. It checks
layer 15 head 7, with a joint clamp of head 6 as a neighboring control.
The same cue, cache writes, and frozen rivals are used. The unmodified
responses must match the factorial receipt. This clamp tests mediation
at one reader and one token position. It does not remove every path from
the cache write to the final answer.

## Qwen3.5-2B Base

Seven paired transcripts supported the contrast. One distinct archive
answer shared a first token with the new notebook answer and was excluded
from the pair geometry. In the fixed-token comparison, the median cosine
moved from **−0.984 to −0.863** and the median null-gain fraction from
**0.177 to 0.504**. The fraction increased in all seven aligned pairs.
Choosing the strongest rivals on the original transcript changed the
result even in the shared-code condition. Under those rivals, the median
cosines were **−0.710** and **+0.582**, and the median null-gain fractions
were **0.704** and **0.813**, with increases in four of seven pairs.
The frozen archive rival equaled the fixed rival in one shared case
and zero distinct cases.

The original and corrected controls qualified four shared conditions
and one distinct condition. No fact qualified under both. The
reconstruction achieved four joint passes in the shared condition,
including two on qualified controls, and zero in the distinct condition.
Neither response-designed arm passed any joint check. Under the frozen
rivals, the local model predicted a positive target pair margin in all
five qualified conditions, and none of these edits passed the joint
native readout. This comparison combines two difficulties, the
accuracy of large extrapolations from local measurements and the gap
between one token pair and complete recall. The qualified behavioral
sample does not support a paired effect estimate.
[2B CUDA factorial receipt](../../visuaml-client/voxel-replay/evidence/local-qwen-archive-factorial-2B-cuda.json)

## Qwen3.5-0.8B Base

On the same seven aligned cases, the fixed-rival median cosine moved
from **−0.987 to −0.946** and the median null-gain fraction moved from
**0.162 to 0.323**. The fraction increased in six of seven cases.
With frozen original rivals, one pair had a zero response row and
therefore no defined cosine. Across the six defined pairs, median
cosines were **−0.707** and **+0.416**, with median null-gain fractions
of **0.705** and **0.726**. Only two of the six individual fractions
increased. The frozen archive rival matched the fixed rival once in
each identity condition.

All seven paired cases passed both original controls and the corrected
notebook controls. Rank-two reconstruction passed both recall checks
on both wordings in **3/7** shared and **7/7** distinct cases. The
canonical cues alone passed in **5/7** shared and **7/7** distinct cases.
Both response-designed writes passed **0/7** distinct cases. The
frozen-rival fit predicted a target pair flip in all seven cases. Six
produced the correct first notebook token on the canonical cue, and
none passed the joint check. On this checkpoint the audit wording
adds a question before the canonical field label. This tests recall
under extra context and makes the two checkpoints' audited wordings
different. The canonical counts provide a common cue.
[0.8B CUDA factorial receipt](../../visuaml-client/voxel-replay/evidence/local-qwen-archive-factorial-0.8B-cuda.json)

## Reader intervention

Both checkpoints reproduced the unclamped margins and response rows for
all 15 evaluated transcript variants. Every clamp left the zero-edit
margins exactly unchanged. When the archive code was distinct, clamping
the query and gate together at head 7 changed the archive response row
by a median absolute norm of **0.354** in each checkpoint. The head-6
control changed it by **0.250** in each. The absolute norm measures the
row difference in logits per unit normalized edit. The smaller model's
archive sensitivity is itself weak under the frozen rival readout, with
a median baseline row norm of **0.433** in the distinct condition.

The head-7 clamp changed how the models read the archive, but failed
to increase median target gain at zero archive drift in the distinct
condition. The change was **−0.154 logits** on 2B and **0.000** on 0.8B.
The corresponding head-6 changes were **−0.186** and **+0.252**.
These interventions implicate the localized reader and its neighbor
in parts of the response. They provide no single-head explanation for
the behavioral advantage of distinct codes.
[2B CUDA reader receipt](../../visuaml-client/voxel-replay/evidence/local-qwen-archive-reader-2B-cuda.json) ·
[0.8B CUDA reader receipt](../../visuaml-client/voxel-replay/evidence/local-qwen-archive-reader-0.8B-cuda.json)

## Next discriminating test

Qualify independent archive and notebook answers using clean transcripts
before freezing new intervention cases. Exchange the donor bases between
the matched archive conditions at a common norm cap. This separates
changes in the available write directions from changes in the model's
response to a fixed direction. Fit against both answer tokens and
recheck within a smaller native trust region before using the local
geometry to exclude or admit a write. Preserve independent wording
checks for the final audit.

## Reproduction

Use the CUDA Torch and locked research environment from the
[rank-two study](QWEN_RESPONSE_RANK_RESULTS.md). Run the factorial
entry point with the checkpoint, the matching qualified-wording receipt,
and an output path. Then run the reader entry point with the same
checkpoint, that factorial receipt, and a separate output path. Both
accept `--device cuda`. The paired summary accepts factorial receipts
by default and reader receipts with `--reader`.

The factorial runner was frozen at `989eefe` and the reader runner at
`d6eb537`. The stored input hashes cover the original Windows file
bytes. Git stores the JSON evidence with LF line endings. To validate a
Windows receipt input hash from a Git blob, restore CRLF before hashing.
The experiment outputs and model inputs are identical across these two
text encodings.

[Factorial runner](../../visuaml-client/voxel-replay/tools/bench_qwen_archive_factorial.py) ·
[Reader runner](../../visuaml-client/voxel-replay/tools/bench_qwen_archive_reader.py) ·
[Paired summary](../../visuaml-client/voxel-replay/tools/summarize_qwen_archive_factorial.py) ·
[Guard geometry](LINEAR_GUARD_RESPONSE.md)
