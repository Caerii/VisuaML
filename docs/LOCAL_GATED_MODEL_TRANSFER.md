# Does the gated midpoint mechanism transfer to Gemma?

The earlier local Qwen experiments found that the two paths of a gated feed-forward block moved together under opposed edits and created a nonlinear score response. This experiment tests the same operations in **Qwen2.5-0.5B** and **Gemma 2 2B** using their pinned local checkpoints. Qwen uses SiLU in this feed-forward branch. Gemma uses GELU and applies RMS normalization after its down projection. [Qwen block 22 study](LOCAL_QWEN_MLP_MIDPOINT.md)

## Comparison

Each model uses the third-from-last decoder block as the source of the opposed edit and the following block as the measurement site. The script selects 64 channels by activation magnitude times down-projection column norm on one calibration quartet. It then applies the previously tested opposing scale of 0.5 to the gate paths of the last input token. Each model gets the same two held-out prompt quartets. Gemma receives its beginning-of-sequence token. The measured output is the difference of the two name scores from the unembedding, before any architecture-specific final logit soft cap. This keeps the readout linear across models.

For each pair of opposed runs, the experiment compares the average feed-forward output with that of running the branch on the average input. Before the down projection, the terms are the same as in Qwen: input normalization, gate activation, and the product of the two paths’ signed half-differences. The latter measures how much the paths move together. A reciprocal scaling control checks that interventions which preserve the product also preserve the score within numerical precision. A separate full-model hook run checks the cached edit on the first test quartet in each model.

## How to include Gemma’s extra normalization

After the down projection, Gemma’s post-feed-forward normalization creates another midpoint effect. The experiment measures it by comparing the mean of the two normalized outputs with the normalization of their mean. It also transports the three upstream terms through this same normalization. Because the effect of one term can depend on what has already been added, the analysis averages each term’s marginal contribution across all six possible orders. Each order starts at the same anchor and ends at the same sum. The resulting allocations therefore add up to the finite change between those endpoints, up to rounding.

Finally, each allocated residual contribution is removed from the actual midpoint and the original remaining layers run from that state. The individual score effects can interact again in the suffix, so the evidence records their closure error. It also checks local reconstruction before and after the extra normalization.

## Local results

The table gives the RMS pre-soft-cap name-score effect of removing each contribution. These are magnitudes. The terms can reinforce or cancel each other.

| Checkpoint | Input normalization | Gate activation | Path co-movement | Output normalization | Complete stage response |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-0.5B, block 22 | 0.02473 | 0.01424 | **0.05151** | 0.0000013 | 0.08353 |
| Gemma 2 2B, block 24 | 0.01316 | 0.01234 | **0.03252** | 0.02567 | 0.05689 |

Path co-movement was the largest term in both models. Its RMS magnitude was 62% of Qwen's complete stage response and 57% of Gemma's. Gemma’s extra output normalization had a magnitude of 45% of the full response and a cosine similarity of +0.995 with it across the eight prompts. The input normalization term opposed the response, with a cosine similarity of −0.977. Qwen has no post-feed-forward normalization at this cut. Its tiny value in that column is from casting the midpoint to float32.

The sum of the individual finite removals matched the complete stage score response to within 0.73% relative RMS in Qwen and 0.19% in Gemma. Before replay through the remaining layers, the reconstructed local residual matched within 6.8e-5 in relative norm across the batches. Swapping the opposing scales changed the score by at most 3.1e-6, and reciprocal scaling changed it by at most 3.8e-6. The live full-model hooks matched all four cached edit scores bit for bit in the first test quartet of each model.

The gate-product identity held across the two architectures. Its contribution to the score depended on the surrounding normalization and on the observed trajectory. The comparison uses a fixed late-block placement, one checkpoint per family, and eight held-out prompts per model.

## Reproduce locally

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
python visuaml-client/voxel-replay/tools/evaluate_local_gated_model_transfer.py --reload
```

[Raw model scores and allocation checks](../visuaml-client/voxel-replay/evidence/local-gated-model-transfer.json)

[The composed-edit study](LOCAL_QWEN_EDIT_COMPOSITION.md) returns to Qwen and tests how the signal created by one edited gate changes the effect of editing a second gate.
