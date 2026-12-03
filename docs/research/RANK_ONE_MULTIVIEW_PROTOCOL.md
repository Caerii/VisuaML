# More checks for the original fast-weight edit

On fresh streams, compare the existing rank-one edit verified on its source and
one calibration view with the same proposal verified on the source and four
calibration views. Unlike the earlier post-check policy, test all allowed doses
against every chosen view. Use the same three trained checkpoints, 24 streams
each, eight writes, three unseen held-out views, and seed offset 12174913.
Include rebuild-every-write and exact versioned retrieval controls. Each policy
receives the same events and held-out views; rotate order across streams.

Count all verification reads and additional view encodings. Report joint recall,
committed edits, prefills, and total stream-loop time including fallback. The
question is whether additional checking improves held-out accuracy and how much
time and reconstruction it costs; compare against rebuilding and retrieval as
well. Data generation and model loading remain outside the timed loop. This is
a synthetic CPU experiment, not evidence of language-model learning.
