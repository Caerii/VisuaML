# Selecting persistent cache edits for complete protected answers

The earlier [key/value factorial](ATTENTION_KEY_VALUE_INTERACTION.md) improved one-token margin prediction in three checkpoints. Here we ask whether the same calculation helps choose a persistent edit when a complete answer and two protected continuations all have to survive greedy decoding.

## Task

For each of four frozen passages, separate the record text from its final cue. The target continuation starts with the highest-scoring token other than the clean greedy winner and uses the clean model's greedy second token given that first token. Two different cues define protected two-token continuations from the unedited cache. This gives a known feasible teacher-forced target continuation without claiming that it is a new fact. We include eight prompt–layer pairs per checkpoint. Qwen also gets two separately reported notebook cases with explicit replacement codes, an archive answer, and a country answer.

The candidate set contains a clean no-op and joint key/value edits at four earlier token positions, with three edit strengths per position. The factual notebook cases use both original notebook positions and the last distractor slot. Pick the changed cache head from the first target token's strongest head gradient. Align its key delta with that query and its value delta with the same clean margin derivative. Apply the resulting native writes once to each candidate cache. Every subsequent query and generated token sees that persistent state.

## Forecast policies

Each policy selects an option before the native candidate outcomes are measured.

- **First token** maximizes the first next-token margin, ignoring the other tokens and guard answers.
- **Instant** estimates both target margins and every guard margin, using only the attention read at the step whose logits are scored.
- **Additive trajectory** propagates clean derivatives from every preceding attention step into each measured margin, omitting the mixed key/value term.
- **Full trajectory** uses the same derivatives and includes the mixed term.

The final three favor a candidate with positive forecast margins for every guard, then maximize the smaller forecast target margin. If every choice forecasts a broken guard, they favor the best worst guard margin. The no-op participates in all rankings.

The tape injects zero-valued independent perturbations at the selected attention output while retaining the native computational history. A later token's derivative can therefore include changes to earlier reads, including changes carried through later layers' caches. The fixed-query head formula predicts each local perturbation from the clean trajectory. The downstream projection is first order. It can miss changes in downstream queries, routing, or the identity of the strongest rival after a finite edit. A cache patch confined to one layer cannot influence lower layers on a fixed token history. The source layer therefore receives the same inputs and has the same queries, while later layers can diverge. This dependency argument applies to the teacher-forced path, where the token identities themselves are held fixed. The oracle simply reports whether any candidate passed all native checks and measures opportunity inside this candidate set.

## Verification

Lean proves that if every token on the expected path is the unique winner under its actual teacher-forced history, greedy decoding emits the whole path. The forecasts do not have certified error bounds, so the benchmark validates with native decoding.

The endpoint uses greedy generation of the full target and protected answers, including the second tokens selected by the edited model's first tokens. The two highest-ranked candidates under each policy, every joint pass, and every near-tied read in the batched scan is checked independently with serial decoding. The receipts keep the serial checks and any batched token disagreements.

## Results

A pass requires both replacement tokens and both full protected continuations. The oracle gives the number of prompt–layer pairs where at least one candidate could pass.

| Checkpoint | Oracle | First token | Instant | Additive trajectory | Full trajectory | Full trajectory, verify two |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-0.8B Base | 8/8 | 5/8 | 8/8 | 5/8 | 7/8 | 8/8 |
| GPT-2 | 5/8 | 5/8 | 3/8 | 5/8 | 4/8 | 5/8 |
| DistilGPT-2 | 7/8 | 6/8 | 7/8 | 6/8 | 7/8 | 7/8 |
| **All** | **20/24** | **16/24** | **18/24** | **16/24** | **18/24** | **20/24** |

The aggregate one-candidate gain over first-token ranking was two cases. The full trajectory policy preserved both guards on 23/24, compared with 18/24 for first-token ranking, and produced the complete target on 19/24 versus 18/24. Verifying the two highest-ranked full-trajectory candidates covered every observed joint success opportunity. Verifying two from the first-token policy covered 18/24. This compares candidate readouts, and the forecast also incurs clean derivative calculations. We did not measure an end-to-end time improvement.

The ranking benefit varied by checkpoint. In Qwen the instantaneous policy already covered all eight, and GPT-2 favored first-token ranking at one candidate. The explicit Qwen notebook tests returned zero joint passes for every policy because none of the one-slot candidates could generate the full requested code. Candidate quality remains a separate requirement.

## Where queries changed

A separate native check replayed the same four passages on all three checkpoints with a physical K/V edit in one lower layer. Under identical forced tokens, every one of the twelve cases had bitwise-identical queries at the edited layer. Queries differed in the next measured attention layer in all twelve. Forcing different next tokens between the clean and edited paths changed the source-layer query in all twelve. This locates the boundary of the fixed-query calculation. The local K/V formula still applies throughout a specified token path in the edited layer. The downstream response and a free-running alternative path need their own evaluation.

## Reproduce

Run from the voxel replay directory with the local checkpoints and the backend on the Python path.

```powershell
python tools/bench_guarded_attention_generation.py $qwen $gpt2 $distilgpt2 guarded-generation.json
python tools/bench_persistent_attention_query_boundary.py $qwen $gpt2 $distilgpt2 query-boundary.json
lean proofs/GreedyAttentionPath.lean
```

[Guarded generation receipt and motif index](../../visuaml-client/voxel-replay/evidence/local-guarded-attention-generation.json) · [Native query-boundary receipt](../../visuaml-client/voxel-replay/evidence/local-persistent-attention-query-boundary.json)