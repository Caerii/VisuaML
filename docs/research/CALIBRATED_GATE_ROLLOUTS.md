# Calibrating a transferred gate across a rollout and a revision

The [curved alignment experiment](NONLINEAR_BOUNDARY_ALIGNMENT.md)
measured how well a transported score represents a receiver's switch.
This experiment asks whether that score can decide a branch selectively
across an entire feedback trajectory. Outside its accepted margin the
policy uses the exact receiver branch. Both routes execute the same
branch-conditioned transition on a shared state. The synthetic task
saturates each state coordinate at the same fixed limits on both paths.
We measure eligible branch lookups, with no inference speed claim.

## Calibrate the event that matters

At each reference state write the wrong-branch margin as

$$
s_t = \begin{cases}
    |\hat m_t| & \text{if the predicted sign differs from the receiver's branch},\\
    0 & \text{otherwise}.
\end{cases}
$$

The shortcut chooses the predicted branch only when $|\hat m_t|>q$.
There is any wrong accepted branch in the trajectory exactly when
$\max_t s_t > q$ on the reference path. Until the first wrong branch,
the selective and reference executions see the same state. If every
reference score is within the bound, an induction gives the exact
reference branch sequence and final state. The Lean proof checks that
deterministic part. The benchmark separately checks that its first
error agrees with closed-loop replay.
[Lean proof](../../visuaml-client/voxel-replay/proofs/CalibratedGateTrace.lean)

Fit the chart and receiver threshold on separate data. Collect $n$
independent calibration episodes and take the
$\lceil(n+1)(1-\alpha)\rceil$-th smallest episode maximum for
$\alpha=0.10$. If that rank exceeds the available episodes, every
decision falls back. Under exchangeability of calibration and test
episodes, the test episode has a probability of at most $\alpha$ of
exceeding the cutoff. The rank argument applies to entire episodes.
Within-episode transitions may depend on earlier transitions. The
guarantee is marginal over the calibration draw and the next episode.
It neither guarantees conditional accuracy among accepted decisions nor
extends to uncalibrated version changes. [Angelopoulos and Bates](https://arxiv.org/abs/2107.07511)

## Local rollout experiments

Train a transferred chart and a receiver threshold for affine, quadratic,
cubic and unrelated teacher gates. Use independent eight-step episodes
at 32 and 128 calibration episodes. The point-residual baseline draws
one randomly chosen step per calibration episode. The episode-residual
rule takes the maximum score error against the receiver's real margin.
The episode wrong-margin rule only needs receiver branch labels.

| Ordinary episodes, 128 calibration episodes | Branch lookups accepted | Episodes with a wrong accepted branch |
| --- | ---: | ---: |
| Fixed margin | 85.22% | 21.65% |
| Point-residual calibration | 69.91% | 5.24% |
| Episode-residual calibration | 61.42% | 0.75% |
| Episode wrong-margin calibration | 70.93% | 7.23% |

Ordinary affine and quadratic receivers accepted 97.74% and 98.28%
of branch lookups with the episode wrong-margin rule. On unrelated
receivers it accepted only 7.85%. Among those accepted unrelated
lookups, 15.79% were wrong. The episode-level metric cannot justify
deploying those rare accepted decisions for a cost-sensitive caller.

With input shift and the original calibration, episode wrong-margin
errors rose to 13.38% of episodes. A threshold revision at step five
raised that figure to 49.33%. Calibration using independent revised
episodes brought it back to 9.01%, with 40.68% of lookups accepted.
Those are descriptive aggregates with repeated calibration sets within
each synthetic model. They are evidence about this workload, with the
formal probability statement scoped to exchangeable episodes.

## Recovering coverage after a known revision

The new cohort exposes the version boundary before use. Compare three
methods with identical budgets of 264 receiver branch labels each.
Recalibration alone spends all 264 on 33 complete trajectories.
The passive and active repair methods spend eight on new-version
probes, fit only a score offset, then calibrate on 32 **independent**
complete trajectories. Active probes bisect the current transition
bracket in the predicted score order. An approximate chart can violate
that ordering, so downstream episode calibration is still required.

| Version change | Method | Branch lookups accepted | Episodes with a wrong accepted branch |
| --- | --- | ---: | ---: |
| Offset | Recalibration alone | 56.63% | 7.09% |
| Offset | Passive offset probes | 82.08% | 6.72% |
| Offset | Active offset probes | 94.61% | 5.70% |
| Shape | Recalibration alone | 70.15% | 7.38% |
| Shape | Passive offset probes | 73.31% | 7.15% |
| Shape | Active offset probes | 80.27% | 7.63% |

Offset repair improves coverage most when the rule actually moved by
an offset. With a changed shape it leaves residual classification
errors and the fresh guard takes more of the decisions. The experiment
supplies the time of revision, shared exact branch operators, and
controlled source/receiver charts. Applying the guarantee to approximate
branch operators, unknown version changes or drift without fresh matching
calibration requires additional evidence.

## Reproduction

From `visuaml-client/voxel-replay` in the Torch research environment:

```powershell
$env:PYTHONPATH=(Resolve-Path ../backend).Path
$env:OPENBLAS_NUM_THREADS='1'
python tools/evaluate_calibrated_gate_rollouts.py evidence/recurrent-boundary-transfer.json evidence/calibrated-gate-rollouts.json
python tools/evaluate_gate_revision_repair.py evidence/recurrent-boundary-transfer.json evidence/gate-revision-repair.json
lean proofs/CalibratedGateTrace.lean
```

[Calibration API](../../visuaml-client/backend/visuaml/fast_weights/gate_calibration.py) ·
[Episode receipt](../../visuaml-client/voxel-replay/evidence/calibrated-gate-rollouts.json) ·
[Revision repair receipt](../../visuaml-client/voxel-replay/evidence/gate-revision-repair.json)
