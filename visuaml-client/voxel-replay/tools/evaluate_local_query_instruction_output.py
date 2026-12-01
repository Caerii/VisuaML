"""Measure native next-token effects of late instruction activation swaps."""

from argparse import ArgumentParser
import json
from pathlib import Path

import torch

from evaluate_local_binding_adjoint import ANCHORS, token_ids
from evaluate_local_binding_interactions import Probe
from evaluate_local_gpt2_query_sequence import task_data
from evaluate_local_query_instruction_depth import states, trials
from evaluate_local_query_instruction_interchange import movement
from evaluate_local_query_instruction_probe import TEST, selected_text
from evaluate_local_query_routing import MODELS, TASKS

OUT = (
    Path(__file__).resolve().parents[1]
    / "evidence"
    / "local-query-instruction-output.json"
)


def kl(reference, candidate):
    return (reference.exp() * (reference - candidate)).sum(dim=-1)


def compare(probe, original, changed, target_base, target_changed):
    donor = original.flip(1)
    before = kl(donor, original)
    after = kl(donor, changed)
    original_top, changed_top, donor_top = [
        probability.argmax(-1) for probability in (original, changed, donor)
    ]
    top_differs = original_top != donor_top
    return {
        "mean_donor_kl_before": float(before.mean()),
        "mean_donor_kl_after": float(after.mean()),
        "fraction_donor_kl_closed": float(1 - after.sum() / before.sum()),
        "donor_kl_improved_rows": int((after < before).sum()),
        "top_token_changed_rows": int((original_top != changed_top).sum()),
        "top_token_matched_donor_on_disagreement": int(
            (top_differs & (changed_top == donor_top)).sum()
        ),
        "eligible_top_token_disagreements": int(top_differs.sum()),
        "two_choice_margin": movement(target_base, target_changed),
        "greedy_tokens": {
            label: probe.tokenizer.convert_ids_to_tokens(values.flatten().tolist())
            for label, values in (("clean", original_top), ("edited", changed_top))
        },
    }


def evaluate(model):
    probe = Probe(model)
    vocab = probe.head.double()
    anchors = vocab[token_ids(probe, ANCHORS)]
    test = {t: task_data(probe, t, "test", anchors) for t in TASKS}
    depth = len(probe.blocks)
    early, late = depth // 4, 3 * depth // 4
    result = {}
    for task, sample in test.items():
        chosen = torch.linspace(0, len(sample.final) - 1, 6).round().long()
        prompts = trials(selected_text(probe, sample, len(chosen)), TEST)
        texts = [s for p in prompts for s in p]
        readout = (sample.readout[chosen] * sample.labels[chosen, None]).repeat(
            len(TEST), 1
        )

        def outputs(interchange=None):
            raw, _ = states(
                probe,
                texts,
                (depth,),
                alignment="fragment-end",
                interchange=interchange,
            )
            hidden = raw[0, 1].reshape(len(prompts), 2, -1)
            distribution = (hidden @ vocab.T).log_softmax(-1)
            return distribution, (hidden * readout[:, None]).sum(-1)

        native, baseline = outputs()
        sham, sham_margin = outputs((0, "swap"))
        assert torch.equal(sham, native) and torch.equal(sham_margin, baseline)
        treatments = {}
        for name, at, kind in (
            ("early-swap", early, "swap"),
            ("late-swap", late, "swap"),
            ("late-random", late, "random"),
        ):
            edited, margin = outputs((at, kind))
            treatments[name] = compare(probe, native, edited, baseline, margin)
        result[task] = {
            "pairs": len(prompts),
            "embedding_swap_exact": True,
            "mean_native_signed_margin": baseline.mean(0).tolist(),
            "treatments": treatments,
        }
    return {
        "revision": probe.revision,
        "early_block": early,
        "late_block": late,
        "tasks": result,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--write", action="store_true")
    group.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    models = {}
    for model in MODELS:
        models[model] = evaluate(model)
        print("Completed native output audit", model, flush=True)
    result = {"format": "visuaml-local-query-instruction-output-v1", "models": models}
    rendered = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.write:
        OUT.write_text(rendered, encoding="utf-8", newline="\n")
    if args.reload:
        assert json.loads(OUT.read_bytes()) == json.loads(rendered)
        print("Reproduced the native next-token intervention audit.")


if __name__ == "__main__":
    main()
