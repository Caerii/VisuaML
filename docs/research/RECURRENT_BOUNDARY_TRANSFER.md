# What transfers when a learned switch moves

The [recurrent learning study](RECURRENT_LINE_REGIONS.md) separated
finding a switching feature from fitting its coefficients. Here the
receiver gets the direction of one gate learned by a source network.
It must learn a new threshold, the shape of the transition around it,
and all coefficients from new observations. The question is whether a
stored direction reduces error at the same receiver search budget.

## What the source provides

Select the best folding checkpoint by its recorded source validation
loss, excluding the arm supplied with the teacher gate. Reproduce that
checkpoint and rank its gates using input activation balance, gate
weight norm and readout weight norm. The selected direction has
absolute cosine greater than 0.99999 with the source teacher's gate.
The recipient receives that fitted direction through a supplied state
coordinate map. No threshold, coefficient, or receiver labels enter
the source selection. The recorded 1.80 s is the source checkpoint
reproduction cost and excludes the earlier checkpoint sweep.

For source coordinate $x=Ty$, a gate with source normal $n$ satisfies
$n^\mathsf{T}x-b=(T^\mathsf{T}n)^\mathsf{T}y-b$. This transfer moves a
direction through a declared interface. It leaves the receiver threshold
free. An affine skip can absorb a sign reversal of an ordinary hinge,
since $[z]_+-[-z]_+=z$. For a squared hinge, the two signs sum to
$z^2$. The receiver's affine skip generally lacks that quadratic
complement, so both signs stay in the search. The Lean development
checks these three identities over integer coordinates. Rational
instances follow after clearing denominators.
[Gate coordinate proof](../../visuaml-client/voxel-replay/proofs/GateCoordinateTransport.lean)

The receiver fits an affine skip with an optional hinge or squared
hinge. The tested families retain the supplied direction but move the
boundary, tilt the direction in addition to moving it, or use a
direction orthogonal to the source teacher's transformed normal. Each
arm sees the same 24 or 72 transitions, the same separate 24 validation
transitions, and the same candidate count in its initial search. The
adaptive geometric refinement uses the same rule for every arm.
Compare the transported neighborhood, a mixed neighborhood of nine
directions, a nine-direction global dictionary, a random bank, and a
bank that copies the source direction without the coordinate map.
Receiver thresholds and both nonlinear orders are considered in every
bank. The measured outcome averages two eight-step rollout errors per
receiver fit on new initial states.

## Blind transfer results

The table reports the median paired rollout RMSE ratio to the global
dictionary, followed by wins for the transferred bank. The two sample
budgets repeat the same receiver systems with nested fitting data.

| Receiver geometry | 24 fit samples | 72 fit samples |
| --- | ---: | ---: |
| Moved boundary | 0.111 · 16/16 | 0.088 · 16/16 |
| Moved and tilted boundary | 0.875 · 11/16 | 0.562 · 11/16 |
| Unrelated boundary | 3.699 · 0/16 | 4.002 · 0/16 |

The transferred direction recovered the correct hinge order in all
32 fits with moved, unrotated boundaries, including squared hinges
absent from the source cell. With the supplied chart, the stronger
budget reached median rollout RMSE 0.00069 on these receivers. Copying
the source direction directly reached 0.04786 under the same budget.
The mixed bank retained the benefit on moved boundaries, while its
unrelated-receiver error remained 29–35% above the global dictionary
in median paired ratios. Reserving a fixed fraction of the search for
transfer still has an opportunity cost when the motif is irrelevant.

## Deciding whether to reuse

The follow-up uses independent receiver seeds and Gaussian transition
inputs. For standardized $X\sim N(0,I)$ and $Y_j=a_j+b_j^\mathsf{T}X+
c_j f(n^\mathsf{T}X)$ with unit $n$, the centered quadratic moment is

$$
M_j=\mathbb E[(XX^\mathsf{T}-I)Y_j]=c_j\,\gamma\,nn^\mathsf{T},
\qquad \gamma=\mathbb E[(Z^2-1)f(Z)],\quad Z\sim N(0,1).
$$

Decompose $X=nZ+W$ with independent orthogonal Gaussian $W$. The
orthogonal covariance cancels the corresponding part of $I$, and the
cross terms integrate to zero. The affine part also vanishes. For the
thresholded hinge, $\gamma$ is the Gaussian density at the threshold.
For the squared hinge it is twice the upper-tail probability there.
When the moment is nonzero, its direction identifies the gate normal
up to sign. This uses the population mechanism behind principal
Hessian directions. [Li](https://escholarship.org/content/qt38m3m5pq/qt38m3m5pq.pdf)

The router estimates these matrices from the receiver's existing fit
samples after removing an affine fit. It takes the leading eigenvector
of $\sum_j M_jM_j^\mathsf{T}$ and reuses the source bank when the
absolute direction match is at least 0.76 and the leading eigenvalue
accounts for at least 0.58 of the total. Otherwise it runs the global
dictionary. The spectral-only control builds its own nine-direction
bank around the estimated direction. Correlated-input trials compare a
supplied whitening transform against applying the same rule directly
to the correlated samples. These checks consume no extra transition
labels. Each comparison charges the selected search and the router's
measured overhead.

The population Gram matrix is rank one for these teachers. If its
nonzero eigenvalue is $\lambda$ and the estimated Gram differs in
operator norm by at most $\epsilon<\lambda$, the sine of the leading
direction's angle error is at most $\epsilon/(\lambda-\epsilon)$.
The estimated leading eigenvalue is at least $\lambda-\epsilon$ by
the Rayleigh quotient. Project its eigenvector equation onto the
orthogonal complement of the population direction to obtain the
bound. The finite-sample thresholds used here provide a routing
heuristic. They do not estimate a certified $\epsilon$.

| Receiver geometry across both Gaussian distributions | Reuse decisions |
| --- | ---: |
| Moved boundary | 62/64 |
| Moved and tilted boundary | 63/64 |
| Unrelated boundary | 1/64 |

The two-way router used about 0.32 ms median for the decision, versus
51.60 ms for standalone scratch search. Its median paired rollout
ratio to scratch was 0.663 at 24 fit samples and 0.521 at 72. Always
transferring had 27 and 26 fits above twice the scratch error,
respectively. The router had zero and one. In the correlated trials,
the known whitening map admitted all 64 moved or tilted fits. Ignoring
correlation admitted 14. The one unrelated false admission also
occurred with that supplied map.

The spectral-only control recovered useful new directions. On the
unrelated receivers it beat scratch in 59/64 fits, but across all
regimes it produced 25 fits above twice the scratch error. It has a
different failure mode from blindly reusing the source. This motivates
a separate choice for high-confidence novel directions.

## Three-way routing on fresh receivers

Freeze a third decision on new seeds. Keep the original reuse branch.
If reuse is denied, select the receiver-only spectral search when its
direction matches the source by at most 0.55 and the leading spectral
share reaches 0.72. Otherwise use the global dictionary. The three
branches reuse the same observations and keep the original search
budget. This policy was specified after the two-way study and evaluated
on a disjoint receiver cohort.

An unstable fit can overflow during repeated quadratic updates even
though all of its fitting errors were finite. A nonfinite rollout or
nonfinite error is stored as a failed schedule with a null numeric
error. Comparisons count that schedule as infinite loss and keep its
receiver in the denominator. No screen sees these hidden trajectories
before it makes a choice.

| Fresh receiver geometry | Three-way decisions, transfer / destination / scratch | Two-way median ratio to scratch | Three-way median ratio |
| --- | ---: | ---: | ---: |
| Moved boundary | 48 / 0 / 0 | 0.125 | 0.125 |
| Moved and tilted boundary | 48 / 0 / 0 | 0.628 | 0.628 |
| Unrelated boundary | 1 / 43 / 4 | 1.000 | 0.239 |
| All 144 fits | 97 / 43 / 4 | 0.664 | 0.265 |

The three-way rule beat scratch on 124/144 fits, compared with 91/144
for the two-way rule. It also exceeded twice the scratch loss eight
times, compared with two for the two-way rule. Always transferring
exceeded that level 46 times and overflowed one unrelated quadratic
rollout. Both selective policies chose a different arm on that case.
The third option lowered typical loss while raising tail risk relative
to the conservative router. Those are separate acceptance criteria.

MLIndex records the three protocols with scope for the coordinate map,
receiver geometry, and sample distribution. The evidence comes from
one reproducible learned donor and controlled single-index receivers.
The receiver changes include the threshold, coefficients, relative
orientation and hinge order. Natural hidden states can involve multiple
gate directions, unknown coordinates and unavailable whitening maps.
Transfer under those conditions requires separate tests.

The [paired activation follow-up](BOUNDARY_ANCHOR_ALIGNMENT.md) estimates
the source score in receiver coordinates without a supplied map. It
separates broad checks of the inferred direction from compatibility
with the receiver’s own labels, and tests acquisition when informative
paired probes are sparse or inaccessible.

## Reproduction

From `visuaml-client/voxel-replay` in the existing Torch research
environment, make the backend importable and run the three stages.

```powershell
$env:PYTHONPATH=(Resolve-Path ../backend).Path
$env:OPENBLAS_NUM_THREADS='1'
python tools/evaluate_recurrent_boundary_transfer.py evidence/recurrent-gate-learning.json evidence/recurrent-boundary-transfer.json
python tools/evaluate_adaptive_boundary_transfer.py evidence/recurrent-boundary-transfer.json evidence/adaptive-boundary-transfer.json
python tools/evaluate_boundary_transfer_triage.py evidence/recurrent-boundary-transfer.json evidence/boundary-transfer-triage.json
lean proofs/GateCoordinateTransport.lean
```

[Fixed-bank receipt](../../visuaml-client/voxel-replay/evidence/recurrent-boundary-transfer.json) ·
[Two-way routing receipt](../../visuaml-client/voxel-replay/evidence/adaptive-boundary-transfer.json) ·
[Three-way routing receipt](../../visuaml-client/voxel-replay/evidence/boundary-transfer-triage.json)
