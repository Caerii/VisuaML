# Paired views recover a specific synthetic invariance

The [protocol](LEARNED_ADDRESS_PROTOCOL.md) was committed as `6dfd0ff` before
the run. A projection estimated from paired mixed observations correctly
retrieved all 256 unseen identities per seed under the nuisance family used for
training, even when its magnitude was tripled. On a new, orthogonal nuisance
subspace, retrieval dropped sharply.

| Query condition | Raw cosine | Learned projection | Random projection |
| --- | ---: | ---: | ---: |
| Ordinary known nuisance | 271 / 768 (35.3%) | 768 / 768 (100%) | 232 / 768 (30.2%) |
| Triple-strength known nuisance | 38 / 768 (4.9%) | 768 / 768 (100%) | 34 / 768 (4.4%) |
| Triple-strength new orthogonal nuisance | 75 / 768 (9.8%) | 47 / 768 (6.1%) | 49 / 768 (6.4%) |

Counts combine three seeds and 256 unseen keys each. The clean-key oracle was
perfect but uses clean identities unavailable to the evaluated methods. The
training procedure recovered the nuisance subspace to numerical precision on
every seed. This near-perfect recovery is expected by construction: paired
observations share exactly the same identity component, and all differences
lie in a fixed eight-dimensional nuisance subspace whose rank is provided to
the estimator. Real paired examples need not satisfy those assumptions.

The result illustrates both a useful mechanism and its limitation: paired
examples can identify a transformation to ignore, but a representation that
ignores one family of changes need not ignore a new family. The test does not
demonstrate learned invariance in a language model, does not train a neural
encoder or update fast weights, and does not use natural language. Its novel
identities are random vectors from the same generating distribution as the
training identities. The deliberate orthogonal shift is a stress test, not an
estimate of typical deployment frequency.

The [receipt](../../visuaml-client/voxel-replay/evidence/local-learned-address.json)
records each seed and the source hash. Reproduce in the
[locked uv environment](UV_RESEARCH_ENVIRONMENT.md), from `visuaml-client/voxel-replay`:
`uv run --project ../.. --locked --group research python tools/bench_learned_address.py <output>`.
