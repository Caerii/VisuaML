# Do broader checks survive stronger shifts?

The four-view rank-one result used calibration and test charts with the same
range of distortion magnitudes. Compare its ordinary held-out views with the
same directions at much larger magnitudes 2, 3, and 4; keep the source and all
calibration views unchanged. The ordinary magnitudes are 0.65, 1.25, and 1.60.
The encoder normalizes its resulting addresses, so these magnitudes are input
perturbations, not distances between final addresses.

Use fresh seed offset 13192517, three checkpoints, 24 streams per checkpoint,
eight writes, and the same events and query directions in each paired condition.
Compare rank-one edits with one and four calibration views, always rebuilding,
and exact versioned retrieval. Assert that the write and fallback counts match
between shifted and ordinary conditions: held-out outcomes must not influence
edits. Report joint, written-record, and untouched-group correctness and use per-checkpoint
results; do not claim out-of-distribution generalization beyond this particular
synthetic perturbation. Time is exploratory and excludes model loading and
fixture generation.
