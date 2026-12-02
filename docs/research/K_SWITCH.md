# When to switch to a latest-write retrieval model

The J-phase architecture policy spent its early budget training several candidates. No primary external recall search completed the geometry rung. This follow-up tests a task-specific shortcut. Read at most 64 labeled development sequences, compare the requested value with what a first-write and a latest-write reader would retrieve, and spend the training budget on one model. The probe requires access to the table boundaries and labeled development examples. It makes a choice before any model is trained.

- **Keep the fixed architecture** if the two readers agree or if newer entries do not improve agreement with the labels.
- **Switch to the latest-write architecture** when the one-sided 95% bounded-difference lower bound on the paired per-sequence gain exceeds five percentage points. This bound describes improvement of the two symbolic read rules on the development distribution. It does not bound the final neural accuracy or protect against a change in the serving task.

The challenger learns the same embeddings, projections and readout as the fixed retrieval-attention architecture. It reads all the input's declared slots and masks older copies of keys that appear later. An unmasked control reads the same slots and has the same parameter count. These are predefined operators. The experiment tests when to choose one.

## Frozen comparison

Use 20 fresh paired seeds, a single CPU thread per policy, and the unchanged J-phase MQAR cap of **1.399 s**. The cap starts before training and development example generation. It includes the switch probe, warmup, scoring, continuation, and checkpoint writes. Each policy gets the same 768 training examples and 64 development examples. J used a larger shared training pool. Report per-seed model accuracy and spend within this new protocol. A policy with no valid checkpoint gets zero accuracy credit. Pair all policies on training streams and seeds. Score against unseen sequences of length 48 after search receipts are sealed. Training and development length is 24. An interrupted run retains its full charge.

| Workload | How to answer |
| --- | --- |
| Upstream MQAR | Return the stored value. The key appears once in the table. |
| Upstream Forgetting MQAR | Return the latest value after a rewrite. |
| First-write control | Use the identical inputs and query positions as Forgetting MQAR and return the original value. |

The fixed prior for the ordinary recall model and the cap come from the J freeze. Broad successive halving can choose among all ten candidates. Two-candidate halving sees precisely the default and challenger. Always switching isolates the downside of applying the challenger without a gate. Extended-table always trains the unmasked challenger. Initializations and training inputs are paired. The amount of training varies with the measured wall clock. The first-write control is a deliberately relabeled workload. Forgetting MQAR is from the independently authored upstream generator. The results concern these readable table formats. [Pinned Zoology revision](https://github.com/HazyResearch/zoology/tree/1ad20d193b6113cae1e8f3c655c300d7b4b3f4bb/zoology/data) · [J-phase results](J_RESULTS.md)

## Results

| Held-out task | Fixed | Broad halving | Pair halving | Extended table | Always latest | Switch policy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary recall | 100.00% | 50.54% | 99.99% | 99.98% | 94.99% | 100.00% |
| Latest-write recall | 37.83% | 22.27% | 76.89% | 73.30% | 99.93% | 99.18% |
| First-write control | 100.00% | 37.62% | 86.17% | 73.15% | 37.39% | 99.95% |

The simultaneous 95% paired intervals on latest-write recall, in percentage points, were [+45.83, +76.86] versus the fixed model, [+61.40, +92.42] versus broad halving, and [+6.78, +37.80] versus two-candidate halving.

| Held-out task | Switched | Median probe | Median selected updates |
| --- | ---: | ---: | ---: |
| Ordinary recall | 0/20 | 0.600 ms | 115.5 |
| Latest-write recall | 20/20 | 0.597 ms | 113.0 |
| First-write control | 0/20 | 0.658 ms | 120.0 |

Across all 60 measured decisions, probe p95 was **0.934 ms**. The complete search budget was 1.399 s. The score process independently verified every eligible checkpoint. One always-latest run on ordinary recall missed the checkpoint deadline and received zero credit. Each of the 60 switch-policy runs saved an eligible checkpoint.

In a post hoc drift test, reusing the same held-out tokens and query positions with the opposite read semantics yielded **50.87%** when development asked for first writes, and **50.46%** when development asked for latest writes. A decision based on development labels inherits changes to what those labels mean.

The preset lower bound is intentionally conservative. With half of queries affected by a rewrite, the expected symbolic margin clears this rule only when about 86% of development sequences prefer the latest write under a simple mixture of the two defined workloads. Individual mixed workloads and unlabeled task changes need their own evaluation.

[Paired measurements and checkpoint audit](../../visuaml-client/voxel-replay/evidence/local-k-switch.json)

## Reproduction

Run from `visuaml-client/voxel-replay` in the research Python environment. Set `J` to the private J directory with its `primary/frozen.json` and pinned upstream `zoology` checkout. Use a fresh output directory.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
foreach ($phase in 'freeze','search','score') {
  python tools/evaluate_k_switch.py $phase J/k-switch J/zoology J/primary/frozen.json
  if ($LASTEXITCODE) { exit $LASTEXITCODE }
}
python tools/audit_k_switch.py J/k-switch J/zoology J/k-receipt.json
python tools/test_k_switch.py
```
