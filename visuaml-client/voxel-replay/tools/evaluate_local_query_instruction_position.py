"""Control absolute readout positions in frozen instruction probes."""

from argparse import ArgumentParser
import json
from pathlib import Path

import torch

from evaluate_local_binding_adjoint import ANCHORS, token_ids
from evaluate_local_binding_interactions import Probe
from evaluate_local_gpt2_query_sequence import GUARD_PROMPTS, task_data
from evaluate_local_query_instruction_depth import (
    ALIGNED_POSITION,
    OUT as DEPTH,
    READOUTS,
    dataset,
    metrics,
    states,
    trials,
)
from evaluate_local_query_instruction_probe import (
    TRAIN,
    TEST,
    evidence,
    fit_pairs,
    selected_text,
)
from evaluate_local_query_routing import MODELS, TASKS

OUT = (
    Path(__file__).resolve().parents[1]
    / "evidence"
    / "local-query-instruction-position.json"
)


def evaluate(model, original):
    probe = Probe(model)
    assert probe.revision == original["revision"]
    anchors = probe.head[token_ids(probe, ANCHORS)].double()
    train = {t: task_data(probe, t, "train", anchors) for t in TASKS}
    test = {t: task_data(probe, t, "test", anchors) for t in TASKS}
    layers = tuple(int(layer) for layer in original["layers"])
    raw = {}
    aligned = {}
    sanity = [
        s for pair in trials(selected_text(probe, test["names"], 2), TEST) for s in pair
    ]
    natural, _ = states(probe, sanity, layers)
    effect = {}
    for j, readout in enumerate(READOUTS):
        neutral, _ = states(
            probe, list(GUARD_PROMPTS), layers, paired=False, alignment=readout
        )
        center = neutral.mean(dim=2, keepdim=True)
        fitted, fit_token = dataset(probe, train, layers, TRAIN, 8, center, readout)
        held, held_token = dataset(probe, test, layers, TEST, 6, center, readout)
        assert fit_token == held_token == original["delimiter_token_id"]
        control, _ = states(probe, sanity, layers, alignment=readout)
        effect[readout] = {
            str(layer): float((control[i, j] - natural[i, j]).norm(dim=-1).max())
            for i, layer in enumerate(layers)
        }
        for i, layer in enumerate(layers):
            row = {
                task: metrics(
                    evidence(
                        held[task][i, j],
                        fit_pairs(
                            torch.cat(
                                [
                                    v[i, j]
                                    for source, v in fitted.items()
                                    if source != task
                                ]
                            )
                        ),
                    )
                )
                for task in TASKS
            }
            if layer == 0:
                assert all(v["ordered_pairs"] == 0 for v in row.values())
            aligned.setdefault(str(layer), {})[readout] = row
            raw.setdefault(str(layer), {})[readout] = original["layers"][str(layer)][
                readout
            ]
        print(model, readout, "aligned", flush=True)
    return {
        "revision": probe.revision,
        "native": raw,
        "aligned": aligned,
        "max_activation_shift_on_names_fixture": effect,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    prior = json.loads(DEPTH.read_bytes())
    result = {
        "format": "visuaml-local-query-instruction-position-v1",
        "position": ALIGNED_POSITION,
        "models": {name: evaluate(name, prior["models"][name]) for name in MODELS},
    }
    rendered = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.write:
        OUT.write_text(rendered, encoding="utf-8", newline="\n")
    if args.reload:
        assert json.loads(OUT.read_bytes()) == json.loads(rendered)
        print("Reproduced instruction trace with position controls.")


if __name__ == "__main__":
    main()
