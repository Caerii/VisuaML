# Learning stable addresses from paired mixed observations

The earlier gain intervention supplied the clean key and nuisance separately.
This prospective test instead presents only mixed 32-dimensional observations.
Each observation is an unseen identity vector plus an 8-dimensional nuisance
vector. From 2,048 pairs known to depict the same training identity, estimate
the nuisance subspace using the top eight right singular vectors of pairwise
differences and remove it. Identity labels themselves are not provided to this
estimator, but the pairing supervision and nuisance rank are supplied.

For three fixed random seeds, evaluate nearest-neighbor retrieval of 256 entirely
new identity vectors from noisy stored observations. Compare raw cosine
similarity, the learned projection, an equally sized random projection, and a
clean-key oracle that is unavailable to the learned methods. Query with ordinary
nuisance, threefold stronger nuisance in the learned subspace, and threefold
nuisance in a distinct subspace deliberately orthogonal to the training
nuisance. The last is a targeted distribution shift, not a sample from the same
distribution. Report each seed separately and the learned subspace alignment.
The purpose is to test whether paired views can recover a useful address when
the key and noise are mixed, and to expose where that invariance fails. This is
not yet an end-to-end neural fast-weight or natural-language experiment.
