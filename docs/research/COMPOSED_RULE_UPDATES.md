# Two memory edits in a new decision chain

Can changing two values inside a trained memory change the procedure it supports? We tested this by putting learned lookups inside a fixed decision program. The first learned value chooses a branch. A second learned value chooses an action record, and a third lookup reads its action. A successful update must follow the new path, preserve a separate old path, and keep the downstream rule usable when the first decision rolls back.

## Task and controls

Each fresh episode uses fourteen records, new key and value assignments, and randomized routing tables. The initial entry goes to one branch. The first edit sends it to the other branch, where the second edit changes the selected action record. The generator checks that neither edit alone can produce the correct new final action. The second rule can also be queried directly. A third, protected query starts on the unchanged branch. The authoritative store rolls back only the first rule by publishing its old value as a new version. The updated downstream rule remains accessible through its direct entry.

The three query types share a chart. Each post-edit and post-rollback stage gets three fresh charts with distortions of 0.65, 1.25, and 1.60. The model saw recall and single-value edit tasks during training, with no decision chains. An external router shared by every arm executes the branches. The learned system supplies the record values. A complete pass requires the correct path and terminal action for all three entries. Intermediate route choices matter even when a wrong path happens to return the right action.

Nine pre-existing hybrid checkpoints cover recall-only, local edit, and cross-context edit training, with three seeds each. Each checkpoint saw 192 fresh episodes, using common episode draws across training objectives. No generation or instruction interpretation is involved.

## Editing two reads at once

Sequential arms cap each rank-one write at 0.65 and fit the second residual against the state left by the first. The order selector uses the [write-order calculation](DELTA_WRITE_ORDER.md) to estimate both source score tables and picks the one with the better lowest margin over the source records.

The joint arm solves both requested residual changes in one system. Write the source addresses as rows of A, the requested score-vector changes in the recurrent component as D, and the memory patch as P. The joint arm fits AP = D. The guarded arm also constrains GP = 0, where G holds the four source addresses on the bypass branch or at possible action leaves. It solves inside the guard nullspace and reports when the target directions cannot both be reached. The two joint arms clip each residual to 0.65 before solving and limit the patch norm to 1.30, the triangle-inequality upper bound on the two sequential writes. An active norm cap can leave a residual error. Actual patch sizes can differ between arms.

For two independent projected directions, a nonzero determinant gives an exact two-row response before the cap. The Lean file proves the scalar coordinate identities after multiplying through by the determinant and shows why arbitrary combinations of guard-invisible directions preserve the guard. The numerical solver supplies the nullspace, rank check, scaling, and realized error. Its guarantee concerns fixed source addresses. The new query charts measure generalization beyond that guarantee.

## Results

Each entry contains 1,728 fresh charts across three checkpoint seeds. Recall-only checkpoints achieved zero complete post-edit passes with every patch arm, while rebuilding their memory from current values achieved 1,721. With explicit edit training:

| Policy | Local training, pair | Local training, rollback | Cross-context, pair | Cross-context, rollback |
| --- | ---: | ---: | ---: | ---: |
| Frozen memory | 0 | 1 | 0 | 2 |
| First then second | 1,545 | 1,605 | 1,591 | 1,631 |
| Second then first | 1,553 | 1,604 | 1,594 | 1,627 |
| Choose order on source margin | 1,565 | 1,608 | 1,604 | 1,632 |
| Joint response fit | **1,575** | **1,615** | **1,625** | **1,636** |
| Joint with exact source guards | 1,563 | 1,598 | 1,592 | 1,616 |
| Rebuild from current records | 1,720 | 1,719 | 1,719 | 1,720 |
| Versioned lookup and fixed router | 1,728 | 1,728 | 1,728 | 1,728 |

The unguarded joint fit improved post-edit exactness over both fixed orders on all three cross-context seeds. Against first-then-second it gained 43 charts and lost 9. Exact source guards preserved five additional bypass traces relative to unguarded fitting, while the complete result fell by 33 charts. The guarded fit raised the mean required patch norm from 0.935 to 1.042. It hit the cap on seven of 576 episodes, which account for at most 21 of the 33 net lost charts. Changing the edit geometry had a cost even on episodes without clipping.

On the cross-context joint fit, 97 main traces failed after the pair of updates. The earliest error was at the first routing decision on 45, the second on 49, and the final action read on 3. Replacing the two edited reads with the current authoritative values in an evaluation-only intervention rescued 94 traces. This locates most failures in the two learned routing lookups on this workload. It leaves a measurable terminal-read error even with correct routes.

After rollback, the joint fit passed 1,720/1,728 charts for the main and bypass entries. Testing the still-current downstream rule directly lowered the complete result to 1,636/1,728. A rollback benchmark that only revisits the main entry misses those additional errors.

The harness times construction, rollback, and serving the three routes. Neural query encoding and the initial prefill are shared across neural arms and excluded. The shared authoritative version writes and diagnostic scoring are excluded. The exact-store arm times local reads with a per-request cache shared across the routes, and the model arms use dense tensor readout. On the cross-context checkpoints, the timed work took 0.89 seconds for joint fitting, 2.40 seconds for rebuilding, and 0.35 seconds for versioned lookup. These figures describe component cost in a single CPU pilot. The exact store is the appropriate baseline when the task reduces to this small explicit rule graph. The next transfer question is whether a neural edit helps when the routing and action interpretation themselves have to generalize to new language.

## Reproduce

From `visuaml-client/voxel-replay`, with Torch, NumPy, the existing hybrid checkpoint, and the VisuaML backend on the Python path:

```powershell
python tools/bench_composed_rule_updates.py evidence/local-x6-hybrid.pt rule-updates.json
python -m unittest discover -s tools -p test_composed_rule_updates.py
lean proofs/GuardedPairReadout.lean
```

[Per-checkpoint results and indexed motif](../../visuaml-client/voxel-replay/evidence/local-composed-rule-updates.json)
