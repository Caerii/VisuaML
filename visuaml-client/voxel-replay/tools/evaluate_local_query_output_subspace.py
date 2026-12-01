"""Fit a four-direction donor intervention using native output gradients."""

from argparse import ArgumentParser
import json
from pathlib import Path

import torch

from evaluate_local_binding_adjoint import ANCHORS, token_ids
from evaluate_local_binding_interactions import BATCH, Probe
from evaluate_local_gpt2_query_sequence import task_data
from evaluate_local_query_instruction_depth import ALIGNED_POSITION, states, trials
from evaluate_local_query_instruction_output import compare
from evaluate_local_query_instruction_probe import TEST, TRAIN, selected_text
from evaluate_local_query_instruction_subspace import OUT as PRIOR, basis_for
from evaluate_local_query_routing import MODELS, TASKS
from residual_suffix import capture_suffix

OUT = (
    Path(__file__).resolve().parents[1]
    / "evidence"
    / "local-query-instruction-output-subspace.json"
)


def local_gradients(probe, texts, late, vocabulary):
    deltas, derivatives = [], []
    for start in range(0, len(texts), BATCH):
        group = texts[start : start + BATCH]
        rows = probe.tokenizer(group, padding=True, return_tensors="pt")
        final = rows["attention_mask"].sum(-1) - 1
        offset = ALIGNED_POSITION - final
        assert torch.all(offset >= 0) and len(group) % 2 == 0
        rows["position_ids"] = (
            torch.arange(rows["input_ids"].shape[1])[None, :] + offset[:, None]
        )
        batch = torch.arange(len(group))
        donor = batch ^ 1
        tape, _ = capture_suffix(
            probe, rows, torch.zeros(len(group), 2, dtype=torch.long), late - 1
        )
        with torch.no_grad():
            output = tape.final_activations().double()
            prob = (output @ vocabulary.T).softmax(-1)
            cotangent = (prob[donor] - prob) @ vocabulary
            origin = tape.hidden[batch, final].double()
        change = torch.zeros_like(origin, requires_grad=True)
        derivative = torch.autograd.grad(
            (tape._terminal(change).double() * cotangent).sum(), change
        )[0]
        deltas.append(origin[donor] - origin)
        derivatives.append(derivative)
    return torch.cat(deltas), torch.cat(derivatives)


def behavioral_basis(deltas, gradients):
    # Compress the symmetric form to the span of the observed rows first.
    q = torch.linalg.qr(torch.cat((deltas.T, gradients.T), dim=1)).Q
    d, g = deltas @ q, gradients @ q
    matrix = d.T @ g
    eig, axes = torch.linalg.eigh((matrix + matrix.T) * (0.5 / len(d)))
    return (q @ axes[:, -4:]).contiguous(), float(eig[-4:].sum())


def effects(delta, gradient, basis):
    projection = (delta @ basis) @ basis.T
    return {
        "predicted_kl_decrease": float((projection * gradient).sum(-1).mean()),
        "energy_fraction": float(projection.square().sum() / delta.square().sum()),
    }


def evaluate(model, previous):
    probe = Probe(model)
    assert previous["revision"] == probe.revision
    probe.model.requires_grad_(False)
    vocabulary = probe.head.double()
    anchors = vocabulary[token_ids(probe, ANCHORS)]
    train = {t: task_data(probe, t, "train", anchors) for t in TASKS}
    test = {t: task_data(probe, t, "test", anchors) for t in TASKS}
    terminal = len(probe.blocks)
    late = previous["late_block"]
    training = {}
    for task, sample in train.items():
        texts = [
            s for pair in trials(selected_text(probe, sample, 8), TRAIN) for s in pair
        ]
        training[task] = local_gradients(probe, texts, late, vocabulary)
    ordinary = {k: d[1::2] for k, (d, _) in training.items()}
    results = {}
    for task, sample in test.items():
        delta, grad = [
            torch.cat([row[i] for t, row in training.items() if t != task])
            for i in (0, 1)
        ]
        chosen, optimum = behavioral_basis(delta, grad)
        raw = basis_for(ordinary, task)
        predicted_train = effects(delta, grad, chosen)["predicted_kl_decrease"]
        raw_train = effects(delta, grad, raw)["predicted_kl_decrease"]
        assert (
            abs(predicted_train - optimum) < 1e-10
            and predicted_train + 1e-10 >= raw_train
        )
        texts = [
            s for pair in trials(selected_text(probe, sample, 6), TEST) for s in pair
        ]
        held_delta, held_grad = local_gradients(probe, texts, late, vocabulary)
        indices = torch.linspace(0, len(sample.final) - 1, 6).round().long()
        readout = (sample.readout[indices] * sample.labels[indices, None]).repeat(
            len(TEST), 1
        )

        def outputs(edit=None):
            captured, _ = states(
                probe, texts, (terminal,), alignment="fragment-end", interchange=edit
            )
            hidden = captured[0, 1].reshape(-1, 2, vocabulary.shape[1])
            return (hidden @ vocabulary.T).log_softmax(-1), (
                hidden * readout[:, None]
            ).sum(-1)

        before, margins = outputs()
        summary = {}
        for arm, basis, edit in (
            ("activation", raw, ("subspace", raw)),
            ("output", chosen, ("subspace", chosen)),
            ("output-matched", chosen, ("subspace-match", chosen, raw)),
        ):
            after, edited_margin = outputs((late, *edit))
            audit = compare(probe, before, after, margins, edited_margin)
            del audit["greedy_tokens"]
            if arm == "activation":
                assert audit == previous["tasks"][task]["arms"]["rank-four"]
            summary[arm] = audit
        results[task] = {
            "training_optimal_predicted_decrease": optimum,
            "training_activation_predicted_decrease": raw_train,
            "held_out_first_order": {
                "activation": effects(held_delta, held_grad, raw),
                "output": effects(held_delta, held_grad, chosen),
            },
            "arms": summary,
        }
        print(
            model,
            task,
            {arm: x["fraction_donor_kl_closed"] for arm, x in summary.items()},
            flush=True,
        )
    return {"revision": probe.revision, "late_block": late, "tasks": results}


def main():
    parser = ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--write", action="store_true")
    group.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    prior = json.loads(PRIOR.read_bytes())["models"]
    result = {
        "format": "visuaml-local-query-output-aware-subspace-v1",
        "models": {m: evaluate(m, prior[m]) for m in MODELS},
    }
    rendered = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.write:
        OUT.write_text(rendered, encoding="utf-8", newline="\n")
    if args.reload:
        assert json.loads(OUT.read_bytes()) == json.loads(rendered)
        print("Reproduced the output-aware subspace comparison.")


if __name__ == "__main__":
    main()
