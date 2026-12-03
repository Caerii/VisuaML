# Verified recurrent swaps improve known recall without wording transfer

The [runner](../../visuaml-client/voxel-replay/tools/bench_qwen2b_verify_recall_swap.py)
at `7de85df` verifies the matrix-only swap found in the
[distractor mediation study](QWEN2B_DISTRACTOR_MEDIATION_RESULTS.md).
For eight reused facts, it tries half and full interpolation from AB
toward BA recurrent matrices. It accepts the smaller dose that returns
both exact known answers while retaining individually correct AB guards,
or falls back to AB. Both candidates are isolated, and decision order
is fixed. The original AB, BA, and full-swap probes reproduce the
mediation receipt wherever the same probes were measured.

| Policy | Known completion | Known direct | Known archive | Known country | Initially correct known guards lost |
| --- | ---: | ---: | ---: | ---: | ---: |
| AB | 8/8 | 5/8 | 7/8 | 8/8 | 0/15 |
| BA | 8/8 | 8/8 | 7/8 | 8/8 | 0/15 |
| Full matrix swap | 8/8 | 8/8 | 6/8 | 8/8 | 1/15 |
| Verified dose | 8/8 | 8/8 | 7/8 | 8/8 | 0/15 |

Six cases accepted half dose and two required full. Nepal's full dose
lost its archive answer and half dose preserved it. The accepted dose
passed the known questionnaire for all eight cases under paired guard
retention, with seven cases exact on all four known probes because
one archive answer was already wrong.

For every policy, the new completion wording, new archive wording and
new country wording were exact on all eight facts. The alternate direct
question was exact in **1/8 AB**, **1/8 verified**, **2/8 full swap**,
and **2/8 BA**. The alternate questions did not enter the decision rule.
The result is specific to these prompts and a donor-bearing counterfactual.
Verifying known readouts improved those readouts without improving exact
recall on this held-out direct wording.

[CUDA receipt](../../visuaml-client/voxel-replay/evidence/local-qwen2b-verify-recall-swap-cuda.json).
