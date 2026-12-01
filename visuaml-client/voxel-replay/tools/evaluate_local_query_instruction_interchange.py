"""Interchange matched answer and quote activations in frozen GPT-2 and Qwen."""

from argparse import ArgumentParser
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from evaluate_local_binding_adjoint import ANCHORS, token_ids
from evaluate_local_binding_interactions import Probe
from evaluate_local_gpt2_query_sequence import GUARD_PROMPTS, task_data
from evaluate_local_query_instruction_depth import READOUTS, dataset, states, trials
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
    / "local-query-instruction-interchange.json"
)


def movement(before, after):
    change = after - before
    counterfactual = before.flip(1) - before
    return {
        "clean_gap_rms": float(counterfactual.square().mean().sqrt()),
        "movement_rms": float(change.square().mean().sqrt()),
        "donor_movement_coefficient": float(
            (change * counterfactual).sum() / counterfactual.square().sum()
        ),
        "changed_toward_donor": int(((change * counterfactual) > 0).sum()),
        "flipped_pair_order": int(
            ((after[:, 0] - after[:, 1]) * (before[:, 0] - before[:, 1]) < 0).sum()
        ),
    }


def evaluate(model):
    probe = Probe(model)
    anchors = probe.head[token_ids(probe, ANCHORS)].double()
    train = {t: task_data(probe, t, "train", anchors) for t in TASKS}
    test = {t: task_data(probe, t, "test", anchors) for t in TASKS}
    width = len(probe.blocks)
    readout = (width - 1,)
    patch_layers = (0, width // 4, 3 * width // 4)
    result = {}
    for site in READOUTS:
        neutral, _ = states(
            probe, list(GUARD_PROMPTS), readout, paired=False, alignment=site
        )
        center = neutral.mean(dim=2, keepdim=True)
        fit, _ = dataset(probe, train, readout, TRAIN, 8, center, site)
        final_center = center[0, 1]
        summary = {}
        for task in TASKS:
            groups = trials(selected_text(probe, test[task], 6), TEST)
            texts = [s for pair in groups for s in pair]
            probe_head = fit_pairs(
                torch.cat([rows[0, 1] for name, rows in fit.items() if name != task])
            )

            def score(interchange=None):
                h, _ = states(
                    probe, texts, readout, alignment=site, interchange=interchange
                )
                normalized = F.normalize(h[0, 1] - final_center, dim=-1)
                return evidence(normalized, probe_head).reshape(len(groups), 2)

            baseline = score()
            trials_by_block = {}
            for layer in patch_layers:
                patched = score((layer, "swap"))
                if layer == 0:
                    assert torch.equal(patched, baseline)
                comparison = {"swap": movement(baseline, patched)}
                if site == "instruction-end" and layer:
                    comparison["random"] = movement(baseline, score((layer, "random")))
                trials_by_block[str(layer)] = comparison
            summary[task] = trials_by_block
        result[site] = summary
        print(model, site, "interchanges complete", flush=True)
    return {"revision": probe.revision, "readout_block": readout[0], "sites": result}


def main():
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--write", action="store_true")
    modes.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    result = {
        "format": "visuaml-local-query-instruction-interchange-v1",
        "models": {m: evaluate(m) for m in MODELS},
    }
    rendered = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.write:
        OUT.write_text(rendered, encoding="utf-8", newline="\n")
    if args.reload:
        assert json.loads(OUT.read_bytes()) == json.loads(rendered)
        print("Reproduced the matched activation interchange experiment.")


if __name__ == "__main__":
    main()
