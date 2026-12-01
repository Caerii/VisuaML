# Carrying the field locator through to a live edit

[The field locator](LOCAL_FIELD_LOCATOR.md) chose one token and read an attribute class from it. This replay tests whether keeping a shortlist recovers errors, and whether the selected class actually produces the intended output under a live edit.

## Protocol

We reuse the 32 fitting, eight development, and 32 test prompts from the locator experiment. Eight additional prompts mention a registered entity but request no field. They are held out from fitting and configuration selection. We first score the anonymous prompts, then substitute one registered entity into each held-out template for live output measurement. Name lookup is explicit. It does not test named entity recognition.

The top-one baseline reads the routing class from the single token with the highest location score. The shortlist alternative computes a weighted mixture of the routing scores from several tokens. The depth, shortlist size, and temperatures are fixed using development data only. The agreement baseline abstains if the two routes differ. Separate controls use a final-token classifier, a supplied span on the test split, or no edit. The supplied-span arm is undefined for prompts that request nothing and is set to abstain there.

Each selected entity and attribute has a fixed residual edit direction inherited from the earlier Qwen experiment. We realize the shortlist and bounded top-one banks with actual hooks at final normalization and compare their activation tensors with the cached predictions. The remaining arms use the cached final residual and the same output projection. This measures next-token decisions only. A second unmodified forward must restore the captured residuals bit for bit.

For the bounded top-one arm, the initial route chooses the token to promote. Its frozen readout makes every competing margin affine in the edit multiplier. A positive slope gives a lower bound on the multiplier and a negative slope gives an upper bound. If a zero-slope competitor fails the margin or the resulting interval is empty, the arm abstains. Otherwise it uses the least nonnegative multiplier that gives the routed token a lead of 0.25, capped at twice the original edit magnitude. A live check verifies the margin for every accepted route. This condition establishes that an edit can produce its selected token on this forward pass. The condition supplies no evidence that the router selected the right attribute.

A routing error and an output error are distinct. We report how often the expected edit class was selected, whether it produced the target after a correct route, and changes on negative prompts. The model remains frozen throughout.

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
python visuaml-client/voxel-replay/tools/evaluate_local_locator_live_edits.py --model-dir <cached-qwen-0.5B-snapshot> --write
python visuaml-client/voxel-replay/tools/evaluate_local_locator_live_edits.py --model-dir <cached-qwen-0.5B-snapshot> --reload
```

[Live replay evidence](../visuaml-client/voxel-replay/evidence/local-locator-live-edits.json)

## Results on Qwen 0.5B

| Method | Correct route on 32 field prompts | Correct answer on 16 positive prompts | Changed top token on 16 field negatives | Changed top token on eight no-request prompts |
| --- | ---: | ---: | ---: | ---: |
| No edit | 16 | 0 | 0 | 0 |
| Final-token classifier | 11 | 2 | 10 | 1 |
| Top-one location | 21 | 6 | 3 | 1 |
| Shortlist mixture, live | 18 | 3 | 3 | 1 |
| Top-one and shortlist agreement | 18 | 3 | 3 | 1 |
| Supplied span | 25 | 6 | 0 | 0 |
| Top-one location with bounded edit strength, live | 21 | 8 | 3 | 2 |

The exact wanted token appeared in the top one, two, three and five places in 21, 27, 28 and 29 prompts respectively. The development-selected mixture used two tokens. It found more candidate locations but lost three correct routes and three correct output tokens. Availability of the right candidate did not make averaging its class scores reliable.

The bounded arm preserved all 13 non-abstaining top-one routes. Their multipliers ranged from 0.375 to 1.299. It recovered the two failures after a correct route. It also made a previously ineffective wrong edit change the output on one additional no-request example. Stronger execution is therefore useful only to the extent that the caller trusts the route. In this study the remaining eight positive failures all occurred before a correct edit was selected.

An independent check compared 400 scalar solves with exact rational boundary enumeration. Both banks matched their cached predictions under live execution, passed the output checks, and restored the original residuals bit for bit.
