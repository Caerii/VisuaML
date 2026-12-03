# Learned projections inside editable memory

Test whether paired-view address learning improves repeated fast-weight edits,
rather than only nearest-neighbor matching. Use the three existing pretrained
synthetic hybrid checkpoints. Construct a four-dimensional nuisance family and
a distinct orthogonal family; train a projection from 1,024 pairs of encoded
views of keys 0–15. The top four directions of paired address differences are
removed, and projected addresses are normalized. The nuisance rank and paired
identity supervision are supplied. Compare against unprojected addresses and a
random projection of the same rank. All methods use four-view verification and
rebuild fallback. Include raw-address rebuild and exact-key retrieval controls.

Evaluate 24 streams per checkpoint, eight writes, using key IDs 16–31, held
out from projection fitting. The pretrained checkpoints themselves have seen
the overall key vocabulary during their original training; these are not new
model-vocabulary identities. Fresh seed offset 15137891 determines pairs and
streams. Test ordinary-strength known-family nuisance, stronger known-family
nuisance, and stronger nuisance in the distinct subspace. Source and calibration
views remain in the known family. Compare the same streams and report joint
recall, accepted writes, prefills, and measured runtime; projection fitting is
outside the stream-loop timing. The orthogonal shift is deliberately targeted.
This is a synthetic input and is not evidence of language-model editing.
