# Discovering which inputs a new circuit needs

The [demonstration router](RING_CONTEXT_ROUTING.md) sometimes found a familiar circuit that fit examples from an unfamiliar task. This experiment changes the evidence. Instead of comparing full predictions, it replaces one input and measures whether a particular output moves. That can rule out every circuit with the same restricted field of view, even if their ordinary predictions look plausible.

## A probe for missing inputs

On a 13-token ring, hold the token at position zero and all but one other token fixed. Replace the other token at distance one through five, then observe the direction-sensitive component at position zero. We take six such contrasts per distance and alternate the side of the replacement. Both observations have independently simulated pointwise error of at most 0.08. A measured change of more than 0.16 therefore certifies a true change on that intervention. A smaller change can leave dependence unresolved.

The three existing routes only use the center and its immediate neighbors. They give exactly zero directional contrast when the replaced token is farther away. A certified contrast at distance two or farther rules out this shared locality assumption for every fixed route, independently of its weights. A selector that itself reads the distant token could carry the missing dependence. The witness gives no unique description of the circuit that produced it.

The [Lean proof](../visuaml-client/voxel-replay/proofs/ReadoutLocality.lean) formalizes this exclusion over arbitrary index and value types. It also proves that the receptive field of a composition is bounded by composing the two declared dependency relations. An exact dyadic fixture shows why this matters: two layers that each average immediate neighbors are equivalent to one weighted average using the center and distance-two neighbors. A distance-two intervention leaves the first layer's center output unchanged and moves the final output by exactly one. Both implementations agree on all 64 fixture inputs.

## From an input witness to a learned correction

We repeat the scan across eight frozen circuit banks, with two attention weighting rules and four seeds. The test includes three directional rules outside the bank and two controls. The probes recover the two planted distances in all 24 novel-task runs, recover distance one on all eight directional control runs, and detect no directional dependency on all eight shared-only controls. The experimental oracle uses independent NumPy target rules. Only the noisy probe responses choose the distances.

The existing route with the best directional training fit becomes the starting prediction. A new module learns a residual from 48 fresh length-13 training examples. Each fitted variant has two correction heads and the same count of 64 trainable parameters, initialization seeds, and 100 SGD steps. The comparisons change which neighbors each head can read:

- **Immediate neighbors** lets both heads see just distance one.
- **Dense radius** lets both heads see every distance up to the farthest witness.
- **Individual distances** assigns one head to each witnessed distance.

A candidate must reduce directional validation MSE by at least 2% on 48 independent length-15 examples. When it fails this check, its test policy falls back to the original route. Test error comes from 96 fresh length-24 rings. We compare the original bank's predictions before and after fitting and verify exact equality of their float64 bits.

## Local results

| Median directional test MSE | Witnessed distances | Existing bank | Immediate neighbors | Dense radius | Individual distances |
| --- | --- | ---: | ---: | ---: | ---: |
| Two distances | 1, 2 | 0.345 | 0.341 | 0.333 | 0.320 |
| Opposite gates | 1, 3 | 0.381 | 0.352 | 0.365 | 0.367 |
| Sparse routing | 2, 4 | 0.340 | 0.340 | 0.328 | 0.263 |

The sparsest target gave the clearest use for the discovery. Its direction-sensitive target uses independent values at distances two and four with zero conditional mean given the center and immediate neighbors. For squared error, the expected directional prediction based only on that local information is zero. A larger head with the same locality cannot learn around this population limit. In the benchmark, all eight nearest-neighbor corrections failed validation for that task. The individual-distance correction passed in four and lowered the median test error by about 23% across all eight.

On opposite gates, the immediate-neighbor correction had the lowest median test error despite provably missing part of the target. The intervention diagnoses where useful information enters. Fitting the relationship to that information can still be harder than improving the portion a model already sees. The individual-distance policy passed validation in four of eight runs for each novel family. This evaluates an explicit residual candidate in a fixed attention grammar.

The [mixed-interaction study](INTERACTION_MOTIF_DISCOVERY.md) follows up by testing which sets of inputs have to enter a computation together.

## Faster fixed-distance attention

An exact-distance head now gathers two neighbors per token and computes only those dot scores. For a fixed feature width, it does work linear in the number of tokens. The original masked path forms a square score matrix. Outputs and input gradients agreed within `4.45e-15` across four sequence lengths and both weighting rules.

| Tokens | Softmax speedup | Signed-weight speedup |
| ---: | ---: | ---: |
| 24 | 1.6× | 1.7× |
| 128 | 5.8× | 5.6× |
| 512 | 32.1× | 33.7× |

The timings compare warmed forward calls on one local CPU thread with batch size four, width eight, float64, and a prebuilt dense mask. They include attention scoring, normalization, and the directional message calculation. They exclude backward passes, training, and the rest of the model. Replaying the evidence compares numeric results and excludes timing fluctuations.

## Reproduction

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python visuaml-client/voxel-replay/tools/evaluate_ring_scope_discovery.py --write
python visuaml-client/voxel-replay/tools/evaluate_ring_scope_discovery.py --reload
lean +leanprover/lean4:v4.35.0 visuaml-client/voxel-replay/proofs/ReadoutLocality.lean
```

The [receipt](../visuaml-client/voxel-replay/evidence/ring-scope-discovery.json) contains all measured contrasts, validation decisions, retained-route test scores, and the two-layer composition check. Query `RING_SCOPE_SIGNATURE` in the [motif index](MOTIF_INDEX.md) for the three dependency witnesses and their correction trials.
