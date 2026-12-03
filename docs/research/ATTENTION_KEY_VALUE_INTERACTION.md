# Attention routing and value edits interact

A key edit changes where a head looks. A value edit changes what it reads there. Editing both can produce a response that either edit would miss in isolation. We tested an exact formula for that interaction at one native attention layer and a first-order predictor of its effect on the model's next-token margin.

## The fixed-query law

Write the original read as pV, with attention probabilities p and value rows V. A key edit changes p to q. A value edit adds ΔV. Holding the query fixed gives three signed terms.

| Term | Read shift |
| --- | --- |
| Key alone | (q − p)V |
| Value alone | pΔV |
| Joint interaction | (q − p)ΔV |

The three terms sum to the combined read shift. The interaction is exactly the result of the joint intervention minus the two separate responses, with the untouched read added back. For one changed key slot, all other logits are fixed and the selected slot's new mass is `sigmoid(logit(p_slot) + δ)`, where δ is the key-induced logit change. The maximum slope of the sigmoid is 1/4, so the mixed read's norm is at most `|δ| × ||Δv|| / 4`. The Lean proof verifies the underlying coordinate identity and the sum over slots using exact integer arithmetic. The numerical check covers native floating-point attention.

## Native comparison

We ran Qwen3.5-0.8B Base, GPT-2, and DistilGPT-2 on six prompts, at two layers per model. Qwen used its native BF16 eager attention on the local GPU. The GPT models used native FP32 eager attention on CPU. The intervention changes one cached key/value slot as seen by the selected attention kernel, during one decode step. In Qwen, it affects the entire group of query heads sharing that cache head. We verify that all native factorial rows have the same query. All other model computations remain native.

The untouched model's runner-up and winner define the signed target margin. One clean backward pass gives the sensitivity of that margin to the selected layer's head output. The experiment uses four candidate slots, with two edit sizes per prompt–layer pair. The aligned direction increases the selected slot's log-odds and points the value toward a higher margin. A separate balanced arm preassigns all four sign combinations of those directions. The comparisons therefore also include cases in which the two changes work against each other. Every candidate is scored with an untouched row, keys-only, values-only, and the joint intervention.

For selection, both forecast policies use the same clean derivative and candidate directions. One projects the combined head response onto the derivative. The other projects just the two isolated responses. Both select the slot with the largest forecast and then compare the chosen slot with the best observed joint native margin in the same candidate set. Their difference measures the value of including the interaction. This is a one-step forecast evaluated on the fixed candidate list, with no fitting to measured intervention outputs.

## Results

Each row covers 96 native factorials and 24 slot choices. Margin error is mean absolute error in next-token logit units. Selection regret is the measured joint margin at the best slot minus the measured joint margin at the chosen slot.

| Checkpoint and direction | Additive margin error | Interaction-aware error | Additive regret | Interaction-aware regret |
| --- | ---: | ---: | ---: | ---: |
| Qwen, aligned | 0.434 | 0.061 | 0.109 | 0.010 |
| Qwen, balanced | 0.273 | 0.060 | 0.182 | 0.010 |
| GPT-2, aligned | 0.144 | 0.011 | 0.021 | 0.000 |
| GPT-2, balanced | 0.092 | 0.002 | 0.083 | 0.000 |
| DistilGPT-2, aligned | 0.231 | 0.009 | 0.024 | 0.000 |
| DistilGPT-2, balanced | 0.142 | 0.004 | 0.080 | 0.000 |

The predicted mixed term agreed in sign with the native final-margin interaction in 383 of 394 cells with a resolved interaction. The filter used an absolute native interaction of at least 0.125 logit for Qwen and 0.01 for the FP32 models. The theoretical one-slot bound held for every calculated head interaction. The maximum absolute difference between the closed-form and native local components was 0.0694 for BF16 Qwen and 7.2e-7 across the FP32 checkpoints.

In 49 of the 576 factorials, the original runner-up became the new greedy winner only in the joint intervention. That causal test demonstrates a role for both components at those chosen amplitudes. Including the mixed term made the slot selector closer to the best observed margin, with **43/144** winner changes versus **41/144** for the additive selector. The latter counts pool correlated probes from six prompts. The main empirical improvement was the margin forecast, with a much smaller change in exact token success. The benchmark concerns one-step changes and leaves long-answer recall and preservation of unrelated answers untested.

## Reproduce

From the voxel replay directory, use local checkpoints and a Python environment that can import the VisuaML backend.

```powershell
python tools/bench_attention_key_value_interaction.py $qwen $gpt2 $distilgpt2 interaction.json
python -m unittest discover -s tools -p test_attention_key_value_interaction.py
lean proofs/AttentionKeyValueFactorial.lean
```

[Per-candidate measurements and indexed motifs](../../visuaml-client/voxel-replay/evidence/local-attention-key-value-interaction.json)