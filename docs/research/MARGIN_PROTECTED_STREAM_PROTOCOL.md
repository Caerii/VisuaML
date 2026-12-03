# Protected answer-margin writes: prospective protocol

The preceding diagnosis found that reproducing the entire desired recurrent read
vector requires more than the allowed update norm, even though some smaller
updates produce the right answer. This study asks whether directly optimizing
the answer margin yields more useful writes on fresh streams.

For each write, constrain the update to a direction orthogonal to all other
source addresses. On the source and one calibration chart, find an approximate
minimum-norm output vector making the requested class beat every alternative by
0.01. A dual coordinate solver checks numerical feasibility and complementary
slackness; non-convergence triggers reconstruction and is not an infeasibility
proof. Try the existing 0.35, 0.65, and 1.0 norm caps. Accept only if the actual
model gets all source and calibration answers right; otherwise rebuild from the
versioned store. Evaluate on three additional charts never used by the solver.

Use the same three trained synthetic checkpoints as the previous study, but a
fresh seed offset (9473011): 24 streams per checkpoint, eight writes per stream,
three revisited records, including deletions and rejected stale writes. Compare
against the original rank-one edit with rebuild, exact-vector protected edit
with rebuild, rebuild every time, and exact versioned retrieval. Rotate policy
order within each stream. Report total wall time including proposal solving,
verification and fallbacks, joint held-out accuracy, committed writes, prefills,
and solver failures. A useful result requires better held-out joint accuracy or
fewer prefills than both edit baselines without hiding increased total cost;
retrieval and rebuild remain essential practical controls. This is a synthetic
memory experiment, not evidence of general continual learning in a language model.

Run under the existing locked uv research environment; do not add an unneeded
optimization dependency. Record the checkpoint, code hashes, versions and seeds.
