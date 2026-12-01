# Give the transformer an exact memory of what each probe found

A probe starts a linear system from a chosen state and watches what happens. That starting state can hide some of the ways the system evolves. A recurrence fitted to the probe can therefore make exact predictions on that trajectory and fail elsewhere. This experiment gives a causal transformer a persistent record of the recurrences it has found and a way to combine them before testing a global shortcut.

## How the evidence combines

A recurrence of order k is a polynomial with leading term X^k. Applying the polynomial to the observed starting state gives zero. The system stores this local fact even when it replaces the current witness with a different one. To combine the facts, it finds the shortest monic polynomial that has zero remainder when divided by each local polynomial. Any multiple of a local polynomial is also zero on that starting state, so the combined rule covers every observed trajectory. A certificate then checks the rule on every basis state. Linearity extends that check to every possible starting state.

The transformer still chooses when to keep probing and when to try a certificate. It receives a learned projection of six exact evidence summaries, including the order of the combined rule and the progress on individual trajectories. Two models share the training cases, teacher actions, initialization, parameter count, and optimization schedule. One sees those summaries and the other's six inputs stay zero. A runtime intervention also zeros those inputs on the trained memory model, keeping the weights fixed.

## Evaluation design

The 30 held-out split cases use larger hidden paired bases than training. The numbered initial probe and the seeded contrast probe see disjoint mode sets by construction. Neither trajectory alone reveals the full recurrence. The previous 15-system suite checks compatibility, including two operators outside the offered grammar. Twelve paired reruns change only the contrast probe seed on existing split operators. The paired runs assess sensitivity to probe choice and share operators with the primary set.

The symbolic controls include the previous policy, the previous heuristic with the new evidence store, and a policy that explicitly completes both primary trajectories before trying a recurrence. All arms have the same transition oracle, global verifier, and 12 actions after a shared initial probe. Every accepted rule was checked against independent dense powers at two fresh starting states and four horizons, through 1,000,000,000,039 steps.

## Runtime replay

The replay receipt contains an open-hypergraph-shaped record of the probe inputs and outputs, the rule fitted to each trajectory, their combination, and the certificate. Removing each input rule in turn and rerunning the combination breaks the global certificate in the selected replay. The verifier returns a concrete starting state and coordinate where it breaks. This establishes the contribution of each rule to that proposal. The separate runtime memory edit tests the learned chooser by recording the first action to change when its memory inputs disappear.

The cached implementation folds the learned evidence projection into the input weight matrix and reuses the causal keys and values. Each cached decision is audited against the full forward pass for logit agreement and matching actions. Discovery times cover the search after the common first probe, including fitting and certification. Training, dense prediction checks, and the untimed cache audit are outside the timing window.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
python visuaml-client/voxel-replay/tools/evaluate_compositional_probe_memory.py --write
python visuaml-client/voxel-replay/tools/evaluate_compositional_probe_memory.py --reload
```

## Results on this machine

| Policy | Original suite | Split probes | Changed contrast probe | Probes on the split suite |
| --- | ---: | ---: | ---: | ---: |
| Previous symbolic policy | 13/13 | 0/30 | 0/12 | 270 |
| Previous transformer | 13/13 | 0/30 | 8/12 | 265 |
| Previous symbolic policy with rule combination | 13/13 | 18/30 | 7/12 | 213 |
| Symbolic policy that actively combines paths | 13/13 | 30/30 | 12/12 | 130 |
| Matched transformer without the evidence summaries | 13/13 | 26/30 | 10/12 | 158 |
| Transformer with evidence summaries, cached or full | 13/13 | 30/30 | 10/12 | 150 |
| Same trained transformer with evidence summaries zeroed at runtime | 13/13 | 30/30 | 8/12 | 190 |

The split cases establish that combining exact local rules expands the search capability. The learned summaries improved coverage against the matched transformer and reduced the probes needed when the same weights were evaluated with their summaries removed. The stronger symbolic policy solved more shifted-probe cases and used fewer probes. On this benchmark, routinely completing both probe paths is a strong strategy. A setting where probes vary substantially in cost or usefulness would test whether learned scheduling adds value beyond it.

[Runner](../visuaml-client/voxel-replay/tools/evaluate_compositional_probe_memory.py) · [Raw traces and interventions](../visuaml-client/voxel-replay/evidence/compositional-probe-memory/results.json) · [Frozen memory policy](../visuaml-client/voxel-replay/evidence/compositional-probe-memory/memory.pt)

In the recorded single-thread Windows replay, cached median discovery took 3.93 ms on the split suite, versus 6.69 ms for full-history inference and 1.76 ms for the strongest symbolic policy. The cache preserves the complete decision trace.
