# Composing two learned edits

The experiment tests a two-step workflow with frozen GPT-2 and Qwen2.5-0.5B. One edit assigns a ticket to a queue code. A separately trained edit converts a queue code into a dispatch code. The second stage receives the first stage's actual emitted token. It receives the original ticket in none of the arms. Training and development prompts only exercise the two stages separately. Confirmation uses new wording for both steps.

For each checkpoint, compare no edit, only the first edit, only the second edit, both edits, and the second edit with the correct intermediate supplied as an oracle. The output is the native full-vocabulary greedy token in both stages. Score the intermediate and final tokens separately and score a complete success only when both match. The workflow schedules the edits explicitly, so this tests execution of a composition with a known schedule. It leaves selection of a composition to later work.

A separate sweep fits rank 1, 2 and 3 readout maps and compares them with no edit. Each rank gets the same examples and searches the same gains on development. The sweep uses isolated stage prompts in confirmation. The composed workflow uses rank 3 fixed in advance, regardless of the sweep. Each code is one token on both local checkpoints.
