# Where instruction information is readable

The [answer-versus-quote probe](LOCAL_QUERY_INSTRUCTION_PROBE.md) transferred better in Qwen than in GPT-2, but the final-token result combined two possible failures. The probe might put the answer below the quote, or it might rank them correctly and place both scores on the same side of its threshold.

## Two readout positions

The experiment uses the same answer and quote prefixes, held-out task families, and paired fragments as the preceding study. It inserts a common `Text:` marker between each instruction and its fragment. At each sampled block entrance, it reads the last token wholly within the instruction and marker, and the final token of the shared fragment. The runner checks that the instruction readout has the same token ID across all prompts within a model. Before the transformer blocks, positional information can still affect the GPT-2 readout.

A separate linear probe is trained at each position and depth. The training excludes the evaluated task family and uses different prefix wording and underlying items. Feature centering uses unrelated training prompts. All probes keep the same fitting rule and use their training midpoint as the decision threshold.

## What the scores mean

- **Correct decision pair** means the probe accepts the answer and rejects the corresponding quote using its fixed threshold.
- **Correctly ordered pair** means the answer has a higher score than its quote. This uses the known pairing for evaluation and does not supply an inference threshold.
- **Across-prompt AUC** measures whether answer scores are above quote scores across all prompts in the same held-out family. It is less forgiving when different pairs have different score offsets.

The comparison measures where a particular linear reading procedure finds the distinction. It does not identify which internal circuit carries it or whether the checkpoint uses it to follow instructions. Adding the shared marker also changes the prompt format relative to the earlier experiment. No task edits are applied in this study.

## Results

Counts below are out of 36 matched pairs, aggregated across the three held-out families. The input is the residual stream just before each numbered block.

| Model | Block | Readout | Correct decisions | Correct order |
| --- | ---: | --- | ---: | ---: |
| GPT-2 | 0 | Instruction end | 36 | 36 |
| GPT-2 | 3 | Instruction end | 0 | 18 |
| GPT-2 | 3 | Fragment end | 8 | 36 |
| GPT-2 | 11 | Fragment end | 0 | 22 |
| Qwen | 0 | Instruction end | 0 | 0 |
| Qwen | 6 | Instruction end | 36 | 36 |
| Qwen | 12 | Instruction end | 18 | 36 |
| Qwen | 18 | Fragment end | 14 | 36 |
| Qwen | 23 | Fragment end | 5 | 36 |

GPT-2's perfect instruction-end result before block zero is a positional confound. All prompts use the same readout token, and no transformer block has processed it. Its input combines that token embedding with a learned absolute position embedding. The prefixes have different token lengths. In the two held-out GPT-2 styles, the delimiter readout positions are 10 versus 14 and 11 versus 18 for answer and quote, using zero-based positions. Qwen's layer-zero token embeddings tied within these pairs. Its later readouts can still reflect both wording and length.

At Qwen's last block, the fragment-end probe ranked every pair correctly with a mean across-family AUC of 0.910. Its training threshold correctly handled only five pairs. Across-prompt score overlap and threshold transfer both matter. GPT-2's last-block fragment-end probe had a mean AUC of 0.549 and also misordered 14 pairs, so changing the threshold alone cannot fix its result. The complete trace includes five sampled blocks per checkpoint and both positions. These figures apply to the shared-marker prompts and the tested linear probes.

## Reproduce locally

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
python visuaml-client/voxel-replay/tools/evaluate_local_query_instruction_depth.py --reload
```

[Depth-by-position measurements for each held-out family](../visuaml-client/voxel-replay/evidence/local-query-instruction-depth.json)

The [absolute-position control](LOCAL_QUERY_INSTRUCTION_POSITION.md) aligns the same readouts at a fixed position and tests which results survive that change.
