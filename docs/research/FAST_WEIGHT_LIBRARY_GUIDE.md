
# Working with recurrent memory in VisuaML

Use the numerical library to calculate an edit, check the assumptions that make it possible, and measure its effects. The examples below run on CPU NumPy.

## Change one read while holding another fixed

A fast-weight memory matrix maps an address to a value. This library stores the address on the first axis and the value on the second. A read is the vector product of the address and the memory matrix.

```python
import numpy as np
from visuaml.fast_weights import protected_edit

memory = np.array([[2., 0.], [3., 1.]])
target = np.array([1., 1.])
protected = np.array([[1., 0.]])
desired_change = np.array([1., -1.])
edit = protected_edit(target, desired_change, protected)

assert edit.matrix is not None
edited = memory + edit.matrix
np.testing.assert_allclose(target @ (edited - memory), desired_change)
np.testing.assert_allclose(protected @ edited, protected @ memory)
```

The protected address already uses the entire first coordinate. The solver writes through the second coordinate. If the target used only the first coordinate, the request would have no solution and the result would contain no edit matrix.

## Check a sequence of reads

`effective_queries` moves each query backward through recorded keys, retention gates, and write strengths. The resulting rows describe how a change to the earlier state would influence each read if the recorded operations stayed fixed. `contributions` computes the amount of the final read attributable to the initial state and to each update.

Run the [complete NumPy example](../../examples/fast_weight_edit_reference.py) to see what happens when a later operation changes. A valid local edit can still behave differently after an intervening nonlinear computation reacts to it.

## Change a model output under constraints

`constrained_edit` accepts callbacks for exact target and protected-output margins, with separate callbacks for their proposed Jacobians. Each accepted step must improve the measured objective and keep already satisfied target and guard bounds. Pass a finite total norm cap and step radius. The result includes the applied step norms, remaining target deficits, guard violations, and why the search stopped. Always score the final candidate with the exact behavior required by your application.

`visuaml.fast_weights.contrast_sets` can compare a desired outcome against the strongest competitors, show ties, and provide a stable smooth loss or an exact margin. Smooth derivatives can guide candidate selection. Exact decoded behavior comes from an independent evaluation.

## Evaluate address geometry and test the verifier

`visuaml.fast_weights.address_atlas` compares singular spectra and overlaps across heads and checks whether probes lie in the union of the measured address spaces. Inspect the certificate witnesses before using a geometric summary to select controls or claim a feasible edit.

`visuaml.fast_weights.fixtures` supplies a deterministic taskbook of independent, related, conflicting, repeated, and compositional associations. The taskbook includes explicitly held-out queries and an independent reference oracle. Its digest binds the fixture specification.

The [research report](R_FAST_WEIGHT_SYNTHESIS.md) gives the measured outcomes, including where the native experiments fell short of their decision rule.
