# When two name cues interact inside a pretrained model

The [mixed-interaction study](INTERACTION_MOTIF_DISCOVERY.md) used matched four-way probes on synthetic functions. This replay applies the idea to live activations in frozen GPT-2 small and Qwen2.5-0.5B. It adapts the indirect-object identification setup, where a sentence introduces two people and later repeats whichever one gives an object away. The next person named should be the recipient. [Original GPT-2 indirect-object study](https://arxiv.org/abs/2211.00593)

## A matched quartet

Each example uses two distinct single-token names. We independently switch the order in which they first appear and whether the first or second person is repeated as the giver. That yields four versions of one sentence. For example, with Mary and John, the first two forms begin with “When Mary and John got to the beach” and differ in who gives the towel.

The target score is the logit for the first registered name minus the logit for the second registered name, using the same registered ordering for all four sentences. This compares two possible next tokens. Other vocabulary tokens remain unconstrained. Picking the recipient requires combining the two cues: which person occupies each position, and which position is repeated. The natural four-way contrast measures how that jointly changes the two-name score.

The training examples pair six sets of names with two templates. Development uses three disjoint name pairs and one different template. Testing uses six more name pairs and two further templates. The experiment treats the 12 held-out quartets as the independent template/name units, with four related prompts per quartet.

## Readability and live effects

At each of two prespecified block outputs, the runner extracts the final-token residual stream. On the training quartets it averages the repeated-position contrast across both name orders and fits four singular vectors. It chooses one block on development prompts by the advantage of this subspace over an equal-norm random subspace.

On each held-out prompt we take the difference between its last-token activation and that of a donor with the opposite repeated position and the same name order. We apply that difference at one live block, leaving the original prompt and its other token positions in place. The four comparisons use:

- The full donor difference.
- Its projection into the training-derived rank-four subspace.
- The same-norm projection onto a seeded random rank-four subspace.
- The part of the donor difference orthogonal to the learned subspace.

The learned subspace is fixed before testing. The donor activation itself supplies the edit direction for each held-out case. This is a causal mediation test with a donor, and gives no measure of prompt-free editing.

## A joint intervention on the same prompt

For the first prompt of each quartet, compute one last-token change from switching name order and another from switching repeated position. On that same original text, replay a zero edit, each change individually, and their sum. The mixed contrast is the joint score minus the two individual scores plus the zero-edit score. It measures whether the later model computation responds additively to those two finite changes. The mixed-difference of the static linear head applied directly to the vectors provides a numerical cancellation control. Removing the hooks and replaying the original prompts must restore the recorded two-token scores bit for bit.

A mixed contrast measures the downstream transformation for this block, prompt and edit size. It does not identify an individual head or prove that the natural task uses the same exact path.

The local `circuit-tracer` fork exposes the same reduction for matched response sets as `InterventionResponses.mixed_contrast`. It takes an explicitly supplied joint arm and can use a matched intervention sham. The VisuaML replay uses direct PyTorch hooks on the original base models, while the fork's tracer utility supports its own feature-intervention backends.

## Local results

Both models preferred the expected name to the other candidate on all 48 held-out prompts. The selected blocks are zero-based. Each cell below counts a change from the expected name to the donor's name among those 48 prompts.

| Model | Block | Full donor | Rank-four projection | Equal-norm random | Orthogonal remainder |
| --- | ---: | ---: | ---: | ---: | ---: |
| GPT-2 small | 9 | 48 | 5 | 0 | 37 |
| Qwen2.5-0.5B | 21 | 48 | 0 | 0 | 48 |

The learned projection shifted the score toward the donor by 2.80 logit units on average in GPT-2 and 1.30 in Qwen. The equal-norm random shifts were 0.26 and 0.45. Thus the learned subspace moved the readout in the expected direction, while the orthogonal remainder alone changed many more choices. These finite effects need not add up to the effect of the full donor.

The [prompt-specific gradient study](LOCAL_BINDING_GRADIENTS.md) uses the same held-out prompts to test whether a context-specific projection can retain more of the donor effect.

The mean absolute mixed contrast was 0.973 logit units in GPT-2 and 1.613 in Qwen. It was below `5.7e-14` in the static linear control. The matched sham agreed with the original clean outputs exactly in GPT-2 and within `1.5e-5` in Qwen. Full clean replays after hook removal reproduced the original scores bit for bit. Natural prompt contrasts were larger, at mean 16.85 and 26.69 logit units, and represent a different intervention: they also change the other token states.

An independent replay of one held-out quartet per model agreed with its saved mixed contrast within `4.8e-6`. The fork change is commit `13252f3` on the local `codex/matched-intervention-responses` branch. Nine focused tests passed, including a local TransformerLens feature intervention. The wheel built and imported from an isolated installation, where its reducer reproduced all 24 recorded live contrasts exactly.

## Reproduction

Use the public pinned safetensors snapshots already cached locally.

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
python visuaml-client/voxel-replay/tools/evaluate_local_binding_interactions.py --write
python visuaml-client/voxel-replay/tools/evaluate_local_binding_interactions.py --reload
```

The [receipt](../visuaml-client/voxel-replay/evidence/local-binding-interactions.json) stores the model revisions, selected blocks, held-out scores, and each arm of the joint replay.
