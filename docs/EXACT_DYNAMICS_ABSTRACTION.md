# Discovering and reusing an exact dynamics rule

The first experiment asks whether a system can build a cheaper computation from observations, reject an attractive but false abstraction, and transfer the verified rule to a system it has never queried. [Experiment runner](../visuaml-client/voxel-replay/tools/evaluate_discovered_dynamics.py)

## Discovery and correction

The training system updates a vector of 16 values by multiplying it by the adjacency matrix of a rook graph. All arithmetic is modulo the prime 65,521 so comparisons are exact. The search receives an opaque next-state function and tries linear recurrences of increasing order. It does not receive the matrix, the graph construction, or the spectrum.

Starting with every value equal to one produces convincing evidence for a one-term law. That trajectory stays in one mode and hides the other two. The verifier checks the proposed matrix identity on every basis vector and gives back a basis input that disproves it. The system queries the same next-state function from that input and finds a three-term recurrence. Since matrix multiplication is linear over this field, a zero residual on the entire basis proves the identity for every initial state.

The revised search used six next-state queries and recovered \(A^3 = 6A^2 + 4A - 24I\) modulo 65,521. It fits the coefficients from the initial states and predicts three subsequent states before requesting the global certificate.

The accepted rule generates two executable artifacts. In the first, the rule determines the coefficients of a frozen tensor macro. The macro represents a long jump as a combination of the first few states. It uses precomputed small powers of the recurrence to handle variable horizons. In the second, the rule determines a program image for the autoregressive word transformer. The transformer runs a single recurrence update for a selected coordinate, emitting and checking its complete instruction trace with both cached and full attention.

## Transfer and failure controls

The rule and executable images are frozen before the transfer fixtures are constructed. The Shrikhande graph is wired differently from the training graph, as witnessed by their different counts of four-cliques. Two other fixtures use a dense change of coordinates to mix the same modes across 64 and 256 state values. Each target must pass its own all-basis certificate before execution. Independent dense binary powers check full state vectors at short and long horizons, and direct iteration checks a short horizon.

Deleting one edge from the Shrikhande graph invalidates the rule and yields a concrete witness. Discovery then fits a new law under a larger order budget and checks a long jump against dense binary powering. A larger rook graph also needs different coefficients. A cycle whose trajectory exceeds the initial order budget yields no rule.

The three original transfer targets matched 72 full-state comparisons, including forecasts 2,305,843,009,213,693,971 updates ahead. The word transformer matched 156 generated tokens for each target's readout. The one-edge edit needed a seven-term rule, which matched the independently computed state at 1,000,000,000,039 updates. A separate process verified the saved macro's hash, loaded it from disk, and matched the dense reference on a fresh 113-state fixture at 17,000,000,019 updates.

## What the comparison establishes

The performance baseline is cached dense binary powering. It already jumps across time in logarithmically many stages. The compact representation saves work by reducing the expensive full-state operations to the few needed to build its basis. Small coefficient operations still depend on the horizon. Benchmark queries vary both the starting state and the horizon. The receipt reports setup and verification separately from warm queries, includes memory and operation counts, and also measures the same compact method in NumPy to isolate the benefit of the representation from the choice of runtime.

On the Windows workstation, nine trials rotated three implementations on logical CPU 2. Over 24 varied queries on the 256-state fixture, the compact method replaced 726 full-state products with 48 full-state products and 726 three-coefficient products. The frozen tensor implementation was 3.00× faster at the median of the paired warm timings. NumPy implementing the compact method was 5.77× faster against the same dense baseline. The dense power table took 2.09 seconds to construct and occupied 30.5 MiB. The target certificate took 71.8 milliseconds. The compact coefficient tables occupied 1,752 bytes, measured separately from the saved executable and the operator.

[Raw evidence](../visuaml-client/voxel-replay/evidence/discovered-dynamics/results.json) · [Frozen macro](../visuaml-client/voxel-replay/evidence/discovered-dynamics/recurrence.pt)

This first experiment uses a deliberately supplied grammar of linear recurrences and an exact symbolic search. The learned object is the rule and its executable representation. The autoregressive transformer executes the generated program. A further experiment would give a learned controller the choice of which representation to propose, what observation to seek after rejection, and when the expected savings justify that effort.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python visuaml-client/voxel-replay/tools/evaluate_discovered_dynamics.py --rounds 9 --write
```
