# Transfer the recall intervention to Qwen3.5-2B Base

Apply the frozen 0.8B footprint, layer 15 head 7 intervention, and layer 15
head 6 control to Qwen3.5-2B Base at the same indices. The target model has
the same full-attention schedule and head geometry at the selected sites.
Fit no parameters and perform no head search on 2B. Build donors natively on
each model rather than copying vectors across checkpoints.

Replay the eight fresh cases and their position-matched questions from the
0.8B experiment. Include the corrected-text cache and self-swap controls.
Report the number of aligned cases out of eight, each exact answer count,
and the first-token new-minus-old margin. Give the directions and
distributions of the joint and query-only shifts and the factorial contrast
`joint - query - gate + native`. Keep all eligible cases in the denominator,
including those that neither edited nor corrected text answers exactly.

The directional replication prediction is that swapping in the completion
query and gate improves the direct-question margin and the reverse
substitution weakens the completion margin. Report exact-answer effects
separately because a positive margin change may leave the generated answer
unchanged. This is an index-transfer test between two related architectures.
A failure can reflect the write footprint, the index choice, or the prompt,
and therefore cannot rule out the motif elsewhere in the larger checkpoint.
