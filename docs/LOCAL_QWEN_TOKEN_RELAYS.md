# How an earlier-token gate edit reaches Qwen’s readout

The earlier three-gate study placed all three interventions at the final input token. This experiment moves the first intervention in block 21 to the last occurrence of either candidate name, which is the repeated name in these prompts. The two later gate edits remain at the readout token in blocks 22 and 23. The checkpoint, channel sets, and opposing scale of 0.75 come from the earlier experiment. [Three-gate study](LOCAL_QWEN_THREE_GATE.md) · [Larger-scale check](LOCAL_QWEN_GATE_QUADRATURE.md)

## How the two attention routes are tested

The block 21 edit changes one token. The later MLPs process each token locally. To reach the readout four tokens to its right, that change must pass through at least one of the later attention computations at the readout. The experiment holds the attention output at that one position fixed in block 22, block 23, or both. The replacement comes from a separate run with the block 21 edit off and the same settings for the later gate edits. The rest of the sequence keeps its own activations, so unclamped attention can still carry information via other tokens.

Each condition measures the change caused by the block 21 edit with the other two gates in all four on/off combinations. The single-edit effect uses both later gates off. The three-gate response is the difference of those four changes, which removes effects attributable to a single edit or a pair.

A period is appended immediately after the original end of every prompt. Both the output readout and the later edits remain at the original final token. Moving only the first edit onto this future token tests the causal direction on the same input shape. Another control moves it back to the readout token. Lean verifies that a stack of causal maps preserves agreement on a prefix and that equal clamped local inputs give equal outputs under arbitrary local nonlinear updates. [Lean proof](../visuaml-client/voxel-replay/proofs/TokenRelayCuts.lean)

## Local results

The table reports RMS name-score effects across 48 held-out prompts. The last column measures the three-gate effect on 16 additional token scores after subtracting their common shift.

| Position and attention condition | Single name-score effect | Three-gate name-score effect | Three-gate token audit |
| --- | ---: | ---: | ---: |
| Earlier name, attention unmodified | 0.05341 | 0.002291 | 0.000552 |
| Earlier name, block 22 held fixed | 0.02341 | 0.000830 | 0.000185 |
| Earlier name, block 23 held fixed | 0.07196 | 0.002271 | 0.000615 |
| Earlier name, both held fixed | **0** | **0** | **0** |
| Readout token, attention unmodified | 0.40158 | 0.034732 | 0.016079 |
| Future token, attention unmodified | **0** | **0** | **0** |

Holding block 22 fixed reduced the earlier edit’s three-gate name-score response by 63.8% in RMS. Holding block 23 fixed left that three-gate magnitude nearly unchanged and increased the single-edit response by about 35%. The two isolated attention routes opposed each other on average. Their sum still missed 30% of the unmodified single-edit response and 65% of the three-edit response in relative RMS. A route can matter on its own and change how the other route acts when both are available.

The two no-effect controls were bit-for-bit exact for all later edit combinations and all audit scores. Earlier-token joint scores matched direct hooks on the full model bit for bit for all 48 prompts. The same-token joint scores differed from the separate experiment without an appended token by at most 2.42e-5 logits. This comparison uses a different sequence shape. The exact no-effect checks compare trajectories within the same shape.

These interventions isolate attention computations at the readout. They leave open which attention heads and earlier positions contribute to the relay in each block.

## Reproduce locally

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
python visuaml-client/voxel-replay/tools/evaluate_local_qwen_token_relays.py --reload
lean +leanprover/lean4:v4.35.0 visuaml-client/voxel-replay/proofs/TokenRelayCuts.lean
```

[Raw token relay measurements](../visuaml-client/voxel-replay/evidence/local-qwen-token-relays.json)

[The head relay study](LOCAL_QWEN_HEAD_RELAY.md) separates the block 22 relay into attention probability changes and value changes and tests which head subsets reproduce its score response.
