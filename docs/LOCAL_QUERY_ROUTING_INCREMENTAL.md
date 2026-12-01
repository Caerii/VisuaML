# Adding task routes without replaying earlier examples

The [task routing study](LOCAL_QUERY_ROUTING.md) trained all routes together. This experiment installs them one at a time. Its two questions are whether a router can learn new tasks without retaining old feature rows, and whether the resulting decisions preserve earlier routes.

## Two ways to update the router

A fixed feature map centers a frozen last-token residual on the mean from unrelated calibration prompts and normalizes it. That center stays the same as tasks arrive. The class weights are fixed too, with each class contributing equal total weight. The statistics policy keeps two arrays for the weighted ridge objective:

```text
A = λI + Σ Xᵀ X
B = Σ Xᵀ Y
W = A⁻¹ B
```

Here each `X` contains the weighted rows for one task and `Y` contains its weighted labels. A new task adds its contribution to the two arrays. The previous feature rows are unnecessary for the update. A Cholesky solve recovers the fit for all installed classes. Because the contributions add, the exact-arithmetic result depends on which classes arrived, independently of their order. The experiment independently solves batch ridge in the dual from all rows at each stage. That batch calculation is a test reference. The incremental update uses only its arrays and the new rows.

The frozen-head control learns each new route by discriminating its task from the same background class. Its old score functions remain fixed, and all installed scores still compete for the output route. This can change a decision even when an older score stays exactly the same. Its binary scores use targets of +1 and −1 and compete with a zero background score. The control has a different score scale, so the same numeric rejection gap does not calibrate the policies to the same rejection rate.

The dense statistics use `d² + 4d` scalars for feature dimension `d`, plus a fixed centering vector. This experiment tests data retention and agreement, without making a memory or latency advantage claim over batch training on these small banks.

## Evaluation

The same three query edits are installed in the two orders from the sequential studies, on pretrained GPT-2 and Qwen. Only an installed task can receive an edit. Future tasks and unrelated prompts are expected to receive no edit. At each stage the audit measures whether earlier correct routes change and whether currently uninstalled or unrelated prompts are accidentally edited. The final route vectors from the two orders must agree. The final edit bank then runs in each native model to check two-choice scores and unrelated full-vocabulary drift.

## Results

The incremental and dual batch weights agreed within 1.4e-14 at every stage, and the final routed predictions agreed exactly across the two orders. Both policies routed all 72 enrolled-task prompts correctly once all tasks were installed. No installed task lost a previously correct route as new tasks arrived.

| Model | Policy | Unrelated prompts edited after all tasks were installed | Mean KL on standard audit | Mean KL on keyword audit |
| --- | --- | ---: | ---: | ---: |
| GPT-2 | Accumulated statistics | 9/25 | 0.002689 | 0.001888 |
| GPT-2 | Frozen heads | 2/25 | 0.000206 | 0.000274 |
| Qwen | Accumulated statistics | 5/25 | 0.000042 | 0.000168 |
| Qwen | Frozen heads | 3/25 | 0.000042 | 0.000113 |

The more severe failure appeared before all tasks were installed. When opposites came first in Qwen, both policies applied its edit to all 48 future names prompts and all 12 future capital prompts. The incremental calculation reproduces the batch objective for the same fixed background-centered feature map even when that objective fails to reject new tasks. The earlier joint router used a center fitted from all available classes. These results do not isolate the effect of changing the center or compare the two policies at matched refusal rates.

## Reproduce locally

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
python visuaml-client/voxel-replay/tools/evaluate_local_query_routing_incremental.py --reload
lean +leanprover/lean4:v4.35.0 visuaml-client/voxel-replay/proofs/RidgeTaskStatistics.lean
```

[Per-stage route changes and live model results](../visuaml-client/voxel-replay/evidence/local-query-routing-incremental.json)

The [support-veto experiment](LOCAL_QUERY_ROUTING_SUPPORT.md) tests whether requiring similarity to a winning task's reference bank can limit false activation.
