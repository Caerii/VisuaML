# Address nuisance-gain intervention

The stronger-shift experiment showed that even rebuilding could not reliably
read facts through highly distorted query addresses. For this controlled
mechanistic test, vary the existing synthetic model's scalar nuisance gain at
inference to 1, 0.5, 0.25, and approximately 0 times its trained value. Apply
the same gain when building source addresses and encoding all query views;
change no other weights. The zero-gain condition retains the model's direct
learned key embedding and effectively exposes an idealized clean key. It is an
oracle-like upper bound for this synthetic input representation, not a generally
available method for real language-model inputs.

Use fresh stream seed offset 14176621 and the same three checkpoints, 24
streams per checkpoint, eight writes. For each gain test four-view-verified
rank-one editing and rebuild-on-every-write on the same events, with ordinary
and stronger held-out shifts paired as in the previous protocol. Include exact
versioned retrieval. Check that ordinary/strong write and rebuild counts agree
for each fixed gain. Report joint held-out accuracy, written-fact and untouched
group recall, accepted edits, and measured loop time. This intervention tests
sensitivity, not whether a network can discover or learn to remove nuisance.
The gain levels are mechanistic probes chosen in advance, not tuned on results.
