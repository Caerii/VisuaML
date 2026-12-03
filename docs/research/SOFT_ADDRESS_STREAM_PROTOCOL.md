# Partial suppression of learned nuisance directions

The previous learned projection improved strong known-family recall but harmed
novel-family recall. On fresh streams, compare the same paired-view estimator
with suppression strengths 0%, 25%, 50%, 75%, and 100%, where the address is
normalized after applying `I - strength * U Uᵀ`. Include a full-rank-loss random
projection, raw-address rebuild and exact-key retrieval as controls. All edit
methods use four-view verification and reconstruction fallback.

Use the prior stream design and supervision, but fresh seed offset 16158473:
three pretrained toy checkpoints, 24 streams per checkpoint, eight writes,
projection fit on key IDs 0–15 and evaluation on 16–31. The checkpoints were
trained on the entire key vocabulary; only projection fitting uses held-out IDs.
Compare ordinary known nuisance, stronger known nuisance, and stronger nuisance
in the deliberately orthogonal family. Use identical streams and queries for
all methods and verify that held-out query shifts do not alter write counts.
Report recall and costs for every preselected strength; do not retrospectively
pick a winner without an additional independent test. Projection fitting is
excluded from reported stream-loop timings, and exact retrieval gets true keys.
These are controlled synthetic perturbations, not language-model evidence.
