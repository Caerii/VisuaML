# Distinguishing current requests from quoted questions

[The candidate-verification experiment](LOCAL_EDIT_VERIFICATION.md) blocked most false edits. Its remaining error was a quoted question that the user had not asked the model to answer. This study tests whether matched examples teach a frozen-state readout to distinguish those cases.

## Matched speech acts

Each pair contains the same complete field question. Its wrapper either asks the model to answer it now or says the question was quoted, withdrawn, recorded as an example, or merely forwarded. The question concerns either the inventory label or the tree variety of a fictional entity. Training, development, and test use different question wordings and wrappers. Forwarding is held out as a test category, with no examples in training or development.

Two ridge readouts use the same 24 labeled training prompts. The matched variant also fits the difference between the active and inactive prompt states in each training pair. This encourages a change in the score when the wrapper changes, without changing which field is mentioned. We test on 16 pairs grouped into eight wrappers. The threshold for each readout is the largest score on an inactive development prompt. We require a strict improvement over that threshold to pass.

## Live replay

The previously fitted locator supplies the proposed field, with its fit and development templates held fixed. We compare the locator alone, the [earlier field-specific veto](LOCAL_EDIT_VERIFICATION.md), the two speech-act vetoes, and a conjunction of the field veto and the matched speech-act veto. With a fixed proposal, the gates can only drop it. The previous Lean proof covers this property of vetoes.

For each anonymous test prompt we substitute one registered fictional name and measure the next token after the bounded edit. The matched speech-act and conjunction arms run with live Qwen 0.5B hooks. Every applied edit must produce its selected token with the prescribed margin. Removing the hooks must restore the original residual tensor exactly. Negatives, wrong fields on active prompts, and missed or abstained requests are all kept in the evidence.

The speech-act labels describe the authored prompt pairs. This is a test of a small supervised readout on frozen Qwen features. It does not show that the backbone distinguishes speaker intent generally or that the learned score has a statistical false-positive guarantee.

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
python visuaml-client/voxel-replay/tools/evaluate_local_request_ownership.py --model-dir <cached-qwen-0.5B-snapshot> --write
python visuaml-client/voxel-replay/tools/evaluate_local_request_ownership.py --model-dir <cached-qwen-0.5B-snapshot> --reload
```

[Receipt with prompts, scores, and live results](../visuaml-client/voxel-replay/evidence/local-request-ownership.json)

## Results on Qwen 0.5B

| Policy | Correct outputs on 16 active requests | Changed outputs on 16 inactive prompts |
| --- | ---: | ---: |
| Locator alone | 9 | 9 |
| Previous candidate-field veto | 8 | 8 |
| Speech-act veto trained on labels | 9 | 6 |
| Speech-act veto with matched differences, live | 9 | 6 |
| Field and matched speech-act vetoes, live | 8 | 6 |

The two speech-act readouts agreed on 31 of the 32 test gate decisions and made identical decisions after the locator's proposals. Label-only training ranked the active prompt above its inactive counterpart in 13 of 16 pairs. With the matched-difference term, the count was 12 of 16. At their respective thresholds, the gates in isolation accepted 13 and 14 active prompts, and both accepted eight inactive prompts.

The matched live veto left two changes on withdrawals, two on forwarding, one on quotations, and one on documentation. The conjunction suppressed an additional correct answer without preventing any additional negative output changes. These results show where the extra readout helped and where matched training offered little benefit. They also show that calibration on a small development split did not control errors on new wrappers.
