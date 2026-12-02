# J-phase architecture selection and verification

The primary comparison uses a single local CPU thread per policy. It starts each policy with a fresh model and charges the task construction, candidate screening, scoring, continuation and checkpoint writes to one wall clock. Eight scope candidates reproduce the three I6 architecture switches. The scope workload uses 2,048 training examples and 32-example batches. The whole-table modular architecture with an aligned readout is the fixed scope comparator. In multi-query associative recall (MQAR), the static architecture is the strongest on the separate, contiguous-query source generator. That generator is also the only training source for the external predictors. Both attention and GRU sequence models see the same input conventions and labels.

The source archive fits four regularized linear predictors. They use early loss history, conventional metrics, centered activation effective rank and a value-swap intervention, respectively. The structure-only prior admits retrieval-equipped models on MQAR. The motif policy applies the full predictor within this shortlist. The shuffled policy uses the same shortlist and permutes the scores. Successive halving reduces the candidate pool at steps 4 and 8 by development loss. The primary search uses 24 paired seeds, a fixed cap per task and a +2-point practical margin. It records simultaneous paired intervals from 12,000 resamples and keeps a score of zero when no saved model meets the deadline. The score phase reads test data only after search receipts exist. A run interrupted before its final receipt consumes its allowance and gets zero credit if restarted. The measured cap includes a small local minimum for the scope workload. One-time archive construction sits outside the per-search cap and is recorded separately. All benchmark search windows used fresh native execution.

Treat the transfer matrix, alternate caps, SCAN, CLRS breadth-first search and ListOps as exploratory. The transfer matrix refits on only one source architecture family at a time. In the crossed comparison it ports its width and retrieval choice to the other family. SCAN uses the original length split and a separate synthetic repeat-and-concatenate source. CLRS uses the pinned graph generator and algorithm with regenerated 16- and 64-node graphs. ListOps uses the original train and test files and an independent stack evaluator checks the labels. The breadth runs match update counts and measure elapsed times. The Windows host remained available to other local work during these single-threaded tests. These are local wall-clock observations under that host workload.

## Local reproduction

Run from `visuaml-client/voxel-replay` in the research Python environment. Use fresh work directories. Fetch and check out the revisions listed below outside the repository. `DATA` refers to the existing private run-data path. `J` refers to a fresh subdirectory of `DATA`. The protocol JSON written by each freeze step records the source inputs and cap. Use a fresh run directory for each independent rerun.

| External input | Revision |
| --- | --- |
| [Zoology](https://github.com/HazyResearch/zoology) | `1ad20d193b6113cae1e8f3c655c300d7b4b3f4bb` |
| [SCAN](https://github.com/brendenlake/SCAN) | `c4b756cbc010d75c912f16c42c8f15dc6b7e6c8f` |
| [CLRS](https://github.com/google-deepmind/clrs) | `876167ac9db53b8c353965d75015269b2d837e3e` |
| [Original ListOps files](https://github.com/nyu-mll/spinn/tree/0e24a35c7be00e9f67814b0c846c3095cfe7632b/python/spinn/data/listops) | `0e24a35c7be00e9f67814b0c846c3095cfe7632b` |

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
foreach ($phase in 'freeze','search','evaluate','verify') {
  python tools/evaluate_j_search.py $phase J/primary J/zoology
}
foreach ($phase in 'freeze','search','score') {
  python tools/evaluate_j_transfer.py $phase J/transfer J/primary/source-fit.json J/zoology
  python tools/evaluate_j_budget_sensitivity.py $phase J/sensitivity J/primary/frozen.json J/zoology
  python tools/evaluate_j_scan.py $phase J/scan-run J/scan
}
python tools/evaluate_j_breadth.py J/clrs J/spinn J/j-breadth.json
foreach ($phase in 'geometry','scaffolding','synthesis') {
  python tools/evaluate_j_development.py $phase "J/j-$phase.json"
}
python -m natural_stories.j_verification evidence/local-i2-nonlinear-certificates.json J/j6.json
python tools/evaluate_j_repair.py DATA/scope-checkpoints/scope-scope_supervised-111-480.npz J/shared-runtime J/j7.json
python -m natural_stories.audit_packaged DATA/naturalstories DATA/futrell-packaged.nc J/offset-check.json
python tools/test_j_search.py
```

The [Natural Stories note](NATURAL_STORIES_ALIGNMENT_NOTE.md) and its aggregate receipts form the maintainer-review packet. The smallest independent check is the final corpus audit command above. It verifies package fingerprint and reproduces the same-word and next-word matched trial counts without model weights. The note includes the participant and story alignment rules and steps to repeat the normalized-score sensitivity analysis.
