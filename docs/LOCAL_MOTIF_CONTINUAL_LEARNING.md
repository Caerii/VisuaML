# Do query edits transfer to new arithmetic requests?

This experiment enrolls addition, then the next-integer task, in two frozen checkpoints from the local Hugging Face cache. It tests whether a small, request-specific change to the model's attention can help on unseen examples while preserving the behavior already enrolled. It also tests whether the model's internal state distinguishes a request from a quotation of that request.

## Method

The runner queries the motif index for three existing records for each model. Task routing provides a separate attention query update for each task, sequential enrollment provides the retention test after each addition, and instruction probing provides matched quotations as training negatives. The runner selects these methods. The routing gate uses the model's frozen pre-edit activations to decide whether to use a newly enrolled edit at inference.

The starting bank covers names, capitals, and opposites. Each new task supplies 12 training prompts with two forms of wording. Its 12 test prompts use different operands and two unseen forms of wording. The quotation audit wraps those test prompts in a quotation instruction held out from training. The new task update is fitted once when enrolled. The old router, task updates, and earlier gates stay frozen. Each new gate compares its score to a cutoff fitted on training negatives. If no new gate clears its cutoff, the original router keeps control.

The topic-only control sees older training tasks and background examples as negatives. The motif policy additionally sees quoted versions of its own training requests. The final generation audit compares no edit, the motif policy's selected edit, and an oracle that always applies the correct task edit. Each arm generates three actual greedy tokens through the local model. The receipt contains token IDs and decoded output. The accuracy measure checks the first token against the requested number word. The paired-token score elsewhere in the receipt only compares the correct word against a one-off alternative.

Retention compares held-out terminal hidden states bit for bit against their pre-enrollment state. For addition, it also checks whether enrolling the next-integer task changes the state reached when addition was first enrolled. A task with a preserved state can still be wrong in both runs. Unrelated and quoted prompts are also audited for edit activation and full-vocabulary change.

## Results

| Final-stage measure | GPT-2 topic only | GPT-2 motif | Qwen topic only | Qwen motif |
| --- | ---: | ---: | ---: | ---: |
| Old-task states preserved | 72/72 | 72/72 | 72/72 | 72/72 |
| Addition states preserved after next-integer enrollment | 12/12 | 12/12 | 12/12 | 12/12 |
| Correct edit on held-out addition | 12/12 | 0/12 | 12/12 | 0/12 |
| Correct edit on held-out next-integer requests | 6/12 | 0/12 | 6/12 | 0/12 |
| Newly enrolled edit fires on held-out quotations | 24/24 | 0/24 | 24/24 | 0/24 |

Before the next-integer task was enrolled, the topic-only gate applied the addition edit to all 12 of its requests in each model. After enrollment it still applied the addition edit to six. The motif gate refused every new-task example. The unchanged old-task states therefore do not establish successful learning with retention. The original router also remained active on six quotes per family in Qwen, and the motif gate triggered a new edit on one unrelated GPT-2 prompt. The quotation result measures suppression of the new edits.

All 48 three-token completions were identical across no edit, the motif policy, and the forced correct edit. No completion began with the requested number word. A secondary inspection counting a correct leading numeral in the decoded sequence yielded 0/12 for GPT-2 addition, 2/12 for GPT-2 next-integer, 12/12 for Qwen addition, and 9/12 for Qwen next-integer, with the same counts in every arm. The paired-token margins moved in some cases without changing the selected token. The prompts test transfer to fresh examples after task-specific fitting, and the Qwen addition baseline already solved this set before either edit was added.

This experiment exposes two separate requirements for selective continual adaptation. The edit must improve model behavior when explicitly selected, and the gate must know when using it helps. Here the forced edit showed no generation gain, so even perfect routing could not have turned these particular edits into a capability improvement. A new edit should pass a held-out generation test under forced selection before it enters the bank. Gate calibration can then use separate development examples covering both new task requests and quoted lookalikes, with held-out test prompts reserved for the final decision.

## Reproduce

Run from the repository root with the two pinned model snapshots already cached locally.

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
python visuaml-client/voxel-replay/tools/evaluate_local_motif_continual_learning.py --reload
```

The [checked-in receipt](../visuaml-client/voxel-replay/evidence/local-motif-continual-learning.json) includes both enrollment stages, model revisions, retrieved motif IDs, collateral effects, and native completions.
