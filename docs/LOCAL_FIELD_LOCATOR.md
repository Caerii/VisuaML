# Finding the requested field without a supplied span

[The earlier field-state experiment](LOCAL_FIELD_STATE.md) supplied the requested field's location. This experiment learns a token selector from training annotations and applies it to all non-padding tokens in an unseen prompt. The same separate routing head then reads the selected token to choose an inventory edit, an orchard edit, or abstention.

## Matcher and split

There are 32 fitting prompts, eight development prompts, and 32 test prompts. Each word pair is used both ways, swapping which field the prompt requests. The test uses different prompt formats, topics, and field pairs from fitting and development. The test cases come from four formats crossed with four field pairs and their reversals, so the 32 prompts are related. Test labels and span offsets are used only for scoring.

The locator learns to rank the final token of the annotated training span above other tokens in the same prompt. The baseline tests token embeddings without context, an offset from the end selected on development data, and a classifier fitted only to the final prompt state. The contextual variants score each token at one of three frozen Qwen depths. One scores the token state alone. The other also uses an elementwise interaction with the final prompt state. Both choose depth by exact location accuracy on the development set. For a fixed checkpoint and method, adding test examples does not alter the selector.

Every selector, including the annotated-span control, passes its selected position to the same classifier trained on first-block states at the annotated training tokens. Matching the span and choosing the correct edit are reported separately. The final-token classifier is trained separately as an alternate approach.

The backbone was frozen. This test verifies where a supervised locator can read useful information. The prompts are still controlled templates, and the benchmark does not run the selected edit on named prompts. It tests the locator and route, which are necessary before widening the edit experiment.

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
python visuaml-client/voxel-replay/tools/evaluate_local_field_locator.py --model-dir <cached-qwen-snapshot> --write
python visuaml-client/voxel-replay/tools/evaluate_local_field_locator.py --model-dir <cached-qwen-snapshot> --reload
```

Pass `--evidence <path>` to choose a different receipt.

[0.5B replay](../visuaml-client/voxel-replay/evidence/local-field-locator.json) · [1.5B replay](../visuaml-client/voxel-replay/evidence/local-field-locator-qwen-1.5b.json)

## Results

| Method | 0.5B exact token | 0.5B correct route | 1.5B exact token | 1.5B correct route |
| --- | ---: | ---: | ---: | ---: |
| Fixed offset from the end | 8/32 | 16/32 | 8/32 | 20/32 |
| Token embeddings | 12/32 | 16/32 | 12/32 | 16/32 |
| Contextual token states | 19/32 | 19/32 | 21/32 | 19/32 |
| Token states with final-prompt interaction | 21/32 | 21/32 | 23/32 | 21/32 |
| Supplied span for diagnostic comparison | 32/32 | 25/32 | 32/32 | 29/32 |
| Final-prompt classifier | — | 11/32 | — | 18/32 |

The final-prompt interaction added two exact locations and two correct routes on each checkpoint relative to the token-only selector. On 0.5B, every exact location routed correctly and every missed location routed incorrectly. On 1.5B, two exact locations still routed incorrectly and the nine missed locations also routed incorrectly. A known correct span improved both checkpoints' counts but still left errors for the readout. The best locator generated three false edit requests and eight missed edits per checkpoint.

Both selected variants used the middle sampled block, depth 12 for 0.5B and 14 for 1.5B. The effect is small on this held-out set, and location accuracy remains a bottleneck. The experiment identifies two independent improvements to test next: finding the right token more reliably and reading its meaning once selected.
