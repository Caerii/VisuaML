# Query and key effects in the late label-related head

The [protocol](QWEN2_LABEL_QUERY_KEY_PROTOCOL.md) and runner were committed as `b768bf6` before the local replay. For layer 18 head 1, we separated its change in attention routing between the `code` and `color` prompts into order-averaged query and key components, with values held to their pairwise mean. We injected each component into the clean code head read and measured the native model's target-versus-code-top logit contrast.

| Intervention | Median normalized contrast change over eight cases | Target token greedy |
| --- | ---: | ---: |
| Query component injected into head read | +0.06059 | 0/8 |
| Key component injected into head read | -0.000034 | 0/8 |
| Both routing components injected | +0.06042 | 0/8 |
| Color query swapped directly into native code head | +0.06075 | 0/8 |

The absolute query-component effect exceeded the key-component effect in **4/4** of the last four cases, meeting the exploratory criterion. The direct query swap changes the selected head's final query while keeping its code-context keys and values; its observed head read agreed with the isolated attention calculation within 4.60e-7. Keys before the label were identical between contexts at recorded precision. The order-averaged query/key read components reconstructed the routing difference within 5.51e-7. Original contrast replay and self-patch checks matched exactly at recorded precision.

These results support a more specific local mechanism: for this late head and these prompts, the label change is associated with a changed final-position query, which redirects attention across an existing prefix. They do not identify the upstream layers that changed the query. The order-averaged query/key split is a chosen algebraic allocation, and the separately injected component vectors may be off manifold. The native query swap is a stronger check of this particular intervention, but it did not make the desired token greedy in these cases.

The eight records and checkpoint were used in prior analyses; the last four are not independent tasks. The contrast is against the original code prompt's first greedy token, not a complete-answer measure. This is not a cross-model law, a safe edit or a continual-learning result. The [receipt](../../visuaml-client/voxel-replay/evidence/local-qwen2-label-query-key.json) contains every case and check.

Reproduce from `visuaml-client/voxel-replay`, with the compatible isolated Transformers environment and local backend on `PYTHONPATH`, using `python -m unittest discover -s tools -p test_qwen2_label_query_key.py` and `python tools/bench_qwen2_label_query_key.py <checkpoint> evidence/local-qwen2-label-heads-transfer.json <output>`.
