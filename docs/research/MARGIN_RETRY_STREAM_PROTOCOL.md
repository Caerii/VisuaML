# Retrying checked fast-weight edits

The earlier check-four policy rejected the first dose that passed its original
checks if it failed extra views, without testing larger allowed doses. This
prospective follow-up tests whether checking every dose recovers useful edits.

Use independent seed offset 11268347, the same three synthetic checkpoints,
24 streams each, eight writes and three held-out views per write. Compare the
original rank-one policy, the earlier check-four policy, a new retry-four policy
that fits on one calibration view but verifies every dose against all four,
four-view fitting, always rebuilding, and exact versioned retrieval. Every
policy sees the same writes and held-out views. Rotated policy order, doses,
solver, and fallback remain unchanged. Count all verification reads and encode
the additional views inside each policy's timed loop.

Report joint held-out accuracy, accepted writes, prefills, verification reads,
and complete stream-loop time. The prospective question is whether retry-four
improves held-out accuracy or accepts more edits than check-four without losing
accuracy, and whether it outperforms rank-one and rebuild on accuracy and time.
Interpret runtime as short local CPU measurements, not production latency, and
do not treat synthetic facts as a language-model continual-learning result.
