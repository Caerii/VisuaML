# Verifying a requested field before applying an edit

[The locator-to-edit replay](LOCAL_LOCATOR_LIVE_EDITS.md) showed that a bounded output edit can reliably promote the selected token. A wrong route can therefore become a more effective wrong edit. This study adds a separately fitted check before editing Qwen 0.5B.

## Experiment

The locator proposes inventory label, tree variety, or abstention. The verifier scores each concrete field independently. For the candidate-conditioned check, Qwen receives the anonymous prompt, the name of the candidate field, and a question asking whether that field was requested. We fit a ridge readout to the resulting frozen final state. The prompt-only control uses the original prompt state and the same field-specific fitting method.

The verifier trains on the earlier fitting split plus six prompts that mention the entity without requesting a field. Separate development prompts calibrate a threshold for each field. We require the score to exceed the largest score on a wrong candidate in development. The earlier 32 field tests and eight no-request tests stay outside fitting and calibration. Six further negatives quote a request or use relevant topic words without making that request. The total is 46 held-out templates with one registered name substituted per case.

The ungated arm uses the earlier locator and bounded edit. The two veto arms preserve the locator's chosen class when it passes the check and abstain otherwise. The unique-candidate arm starts from both possible edits and accepts when exactly one field passes. This may recover an edit missed by the locator, and it can introduce a new false edit.

Lean checks the structural veto property. Any accepted route equals the original proposal. This guarantees that a veto can only remove proposals, even if its score is poorly calibrated. It gives no bound on false negatives and no statistical guarantee on fresh prompts. The unique-candidate arm has a different contract. [Lean proof](../visuaml-client/voxel-replay/proofs/DisjointEditRouting.lean)

Both candidate-conditioned arms ran live hooks. Their residuals must match the cached predictions exactly, and removing the hooks must restore the original residuals. The model and its label embeddings stay frozen. The verifier shares the same backbone as the locator, with separate training objectives and feature inputs. The benchmark does not measure its extra inference cost.

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
python visuaml-client/voxel-replay/tools/evaluate_local_edit_verification.py --model-dir <cached-qwen-0.5B-snapshot> --write
python visuaml-client/voxel-replay/tools/evaluate_local_edit_verification.py --model-dir <cached-qwen-0.5B-snapshot> --reload
lean +leanprover/lean4:v4.35.0 visuaml-client/voxel-replay/proofs/DisjointEditRouting.lean
```

[Calibration and live replay receipt](../visuaml-client/voxel-replay/evidence/local-edit-verification.json)

## Local results on Qwen 0.5B

| Policy | Correct field routes | Correct answer on positive requests | Changed top token on field negatives | Changed top token on no-request prompts | Changes on the six hard negatives |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ungated bounded edit | 21/32 | 8/16 | 3/16 | 8/14 | 6/6 |
| Prompt-only veto | 17/32 | 2/16 | 1/16 | 2/14 | 2/6 |
| Candidate-conditioned veto, live | 20/32 | 4/16 | 0/16 | 1/14 | 1/6 |
| Unique accepted candidate, live | 18/32 | 7/16 | 5/16 | 1/14 | 1/6 |

The candidate-conditioned veto retained only one of four development true candidates at the zero-false-accept threshold. That strict threshold reduced changed outputs on the 30 held-out negative prompts from 11 to one, and it also suppressed four of the eight previously correct positive outputs. The remaining false edit came from a message that quoted another person's question about the tree variety.

Allowing the verifier to replace the prior route recovered three positive answers relative to the veto. It also produced five changes on field negatives. The result favors using this particular verifier to withhold a suspect edit when unintended changes matter most. Its precision and recall remain limited on requests embedded in quotations and on other prompts outside the supported field grammar.

As a diagnostic only, we ranked the original proposals by their margin above each field's calibrated threshold. Four correct proposals scored above every incorrect proposal in the candidate-conditioned readout. None did in the prompt-only readout. This uses the test labels to inspect ordering and does not set a new threshold.
