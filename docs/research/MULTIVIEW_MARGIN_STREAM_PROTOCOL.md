# More calibration views for protected fast-weight edits

The preceding margin experiment checked each update against a source and one
calibration view; held-out performance was poor. This prospective test asks
whether three additional, independently generated calibration views improve
generalization, and whether fitting to them differs from checking them after
fitting to one view. It does not assume the prior overfitting explanation is true.

Use a fresh generator seed offset 10349701 and the same three synthetic
checkpoints, 24 streams per checkpoint, eight writes and three held-out views per
write. Preserve the three held-out views from the existing stream fixture; draw
three additional views independently at noise magnitudes 0.65, 1.25 and 1.60.
All policies receive identical events and held-out views. Compare the original
rank-one edit with fallback; the previous one-view margin edit; one-view margin
edit accepted only when all three extra views also pass; margin fitting and
verification on all four views; rebuild on every write; and exact versioned
retrieval. Use the same dose caps, margin, convergence checks and rebuild
fallback as the preceding experiment. Rotate policy order across streams.

Count model encoding and verification for extra views and measure complete
per-policy stream-loop time, including proposal solving and rebuilding. Report
held-out all-record accuracy, writes accepted, prefills, solver nonconvergence,
and total time. The prospective practical test is whether a multi-view policy
beats the one-view policy on held-out accuracy without exceeding rebuild's total
cost; separately compare accuracy and time to original rank-one and retrieval.
Treat short CPU timings as exploratory, not as production benchmarks. The
dataset is synthetic and not a continual-learning claim about language models.
