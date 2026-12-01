# Choosing a shortcut and the next observation

The previous [dynamics experiment](EXACT_DYNAMICS_ABSTRACTION.md) used a fixed search over recurrences. This experiment gives a frozen causal transformer a choice of exact shortcut families and a budget for deciding which observations to make. [Runner](../visuaml-client/voxel-replay/tools/evaluate_adaptive_abstractions.py)

## What the model chooses

Each episode starts with one shared probe. It sends the operator a vector whose coordinates are numbered and observes the next state. After that, the model can extend that trajectory, start or extend a seeded contrast trajectory, or probe the basis input returned by a failed certificate. It can also propose independent scaling, routing by a permutation, or a linear recurrence. A shared fitter supplies a candidate's coefficients or routing indices from the observations. The chooser sees summaries of the observation history and which actions are available. The underlying matrix stays inside the transition oracle and certifier.

A fit on one trajectory can hide other modes. For a linear operator, once an exact recurrence holds on a trajectory, advancing that trajectory preserves the relation. Both policies stop spending probes on a trajectory once it has an exact fit. They can use a new starting state to expose missing modes. Every accepted shortcut must pass the global matrix identity check. Failed checks return a concrete basis input and are counted.

The model is trained on small generated operators with hindsight labels from the exact verifier. Training includes operators whose first probe hides a mode. The held-out suite is generated after the model is serialized and loaded back. It uses different construction procedures, including repeated-eigenvalue Jordan blocks, affine permutations, hidden-mode operators, and graphs. Two unstructured operators serve as controls outside the offered grammar.

## Comparison and transfer

The symbolic baseline uses an evidence-guided decision rule with the same candidate fitter, available probes, validation, and budget. A second control gives the same frozen transformer only its latest observation summary. The receipts record the order of actions, transition probes, certificates, dense products inside certificates, and elapsed time. The timing covers adaptive discovery after the common initial probe. Training and later execution checks are measured separately or left outside that timing window.

The accepted shortcuts are checked against independent dense binary powers for three fresh starting states and four horizons. For recurrence cases, the same frozen executable is reused without recompilation on a certified relabeling. The rook-to-Shrikhande case reuses the executable on a graph with different wiring. These checks distinguish transferring a policy to new operators from transferring a single compiled rule across operators.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python visuaml-client/voxel-replay/tools/evaluate_adaptive_abstractions.py --write
python visuaml-client/voxel-replay/tools/evaluate_adaptive_abstractions.py --policy visuaml-client/voxel-replay/evidence/adaptive-abstractions/policy.pt
```

## Local results

All times are medians across the same 15 held-out episodes on one Windows CPU thread. The incremental transformer caches the keys and values of past observations so it can compute only the newest token. An untimed audit compared its logits with the full-history forward pass and required identical actions and complete decision traces.

| Chooser | Certified systems | Probes | Certificate attempts | Dense matrix products in certificates | Discovery time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Symbolic search | 13/13 | 64 | 26 | 16 | 1.33 ms |
| Transformer, whole history | 13/13 | 78 | 21 | 16 | 6.65 ms |
| Transformer, cached history | 13/13 | 78 | 21 | 16 | 4.04 ms |
| Same transformer, latest summary only | 9/13 | 112 | 24 | 7 | 11.23 ms |

All arms stopped without a certificate on both out-of-grammar controls. The three arms covering all 13 supported systems each passed 156 exact answer checks and 84 checks reusing frozen recurrence executables. The transformer avoided five inexpensive certificate rejections while performing the same number of dense matrix products as symbolic search. The history ablation measures the effect of shortening the context of this particular frozen policy.

[Raw results](../visuaml-client/voxel-replay/evidence/adaptive-abstractions/results.json) · [Frozen policy](../visuaml-client/voxel-replay/evidence/adaptive-abstractions/policy.pt)

## Runtime interpretation

VisuaML has [open-hypergraph export](BIDIRECTIONAL_INTEGRATION_SUMMARY.md), [typed graph capture and rewrites](COMPILER_LAB_V2.md), and [activation intervention replay](../visuaml-client/voxel-replay/release/chapters/activation-interventions.md). The adaptive experiment currently records which action was taken and what the verifier returned. The next experiment can connect these receipts to a graph whose operations consume and produce named tensors. Each run can attach the step, tensor version, and branch decision to that graph. A rewrite changes the graph and earns a separate equivalence certificate.

A concrete first target is an operator whose first probe misses a mode. Capture the failed recurrence check, replace the next probe with the verifier's witness, and rerun from the same state. Measure whether the witness exposes the missing mode and leads to a certificate. That intervention tests the role of a particular observation in the search. Patching one head's cached values and replaying the same prefix asks a separate question about the transformer's decision. Compare any effect with the known synthetic construction before drawing conclusions about the mechanism.
