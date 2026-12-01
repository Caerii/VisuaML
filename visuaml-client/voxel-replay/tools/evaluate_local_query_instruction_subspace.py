"""Test whether low-rank instruction swaps carry native next-token effects."""

from argparse import ArgumentParser
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from evaluate_local_binding_adjoint import ANCHORS, token_ids
from evaluate_local_binding_interactions import Probe
from evaluate_local_gpt2_query_sequence import task_data
from evaluate_local_query_instruction_depth import states, trials
from evaluate_local_query_instruction_output import OUT as PRIOR, compare
from evaluate_local_query_instruction_probe import TEST, TRAIN, selected_text
from evaluate_local_query_routing import MODELS, TASKS

OUT = (
    Path(__file__).resolve().parents[1]
    / "evidence"
    / "local-query-instruction-subspace.json"
)
ARMS = ("full", "rank-one", "rank-four", "remainder", "rank-four-random")


def read(probe, sample, styles, n, layers):
    groups = trials(selected_text(probe, sample, n), styles)
    text = [s for pair in groups for s in pair]
    captured, _ = states(probe, text, layers, alignment="fragment-end")
    return text, captured[:, 1].reshape(len(layers), len(groups), 2, -1)


def basis_for(deltas, held_out):
    rows = torch.cat([v for task, v in deltas.items() if task != held_out])
    _, singular, right = torch.linalg.svd(
        F.normalize(rows, dim=-1), full_matrices=False
    )
    assert singular[3] > singular[0] * 1e-8
    return right[:4].T.contiguous()


def evaluate(model, previous):
    probe = Probe(model)
    assert probe.revision == previous["revision"]
    vocab = probe.head.double()
    anchors = vocab[token_ids(probe, ANCHORS)]
    train = {t: task_data(probe, t, "train", anchors) for t in TASKS}
    test = {t: task_data(probe, t, "test", anchors) for t in TASKS}
    terminal = len(probe.blocks)
    late = 3 * terminal // 4
    assert late == previous["late_block"]
    deltas = {}
    for task, sample in train.items():
        _, captured = read(probe, sample, TRAIN, 8, (late,))
        deltas[task] = captured[0, :, 0] - captured[0, :, 1]

    summaries = {}
    for task, sample in test.items():
        basis = basis_for(deltas, task)
        text, clean = read(probe, sample, TEST, 6, (late, terminal))
        delta = clean[0, :, 0] - clean[0, :, 1]
        energy = delta.square().sum()
        projected = (delta @ basis) @ basis.T
        remainder = delta - projected
        torch.testing.assert_close(
            remainder @ basis, torch.zeros_like(delta @ basis), rtol=0, atol=1e-10
        )
        torch.testing.assert_close(
            energy,
            projected.square().sum() + remainder.square().sum(),
            rtol=1e-12,
            atol=0,
        )
        chosen = torch.linspace(0, len(sample.final) - 1, 6).round().long()
        readout = (sample.readout[chosen] * sample.labels[chosen, None]).repeat(
            len(TEST), 1
        )

        def outputs(hidden):
            return (hidden @ vocab.T).log_softmax(-1), (hidden * readout[:, None]).sum(
                -1
            )

        native, original_margin = outputs(clean[1])
        metrics, margins = {}, {}
        settings = (
            ("swap",),
            ("subspace", basis[:, :1]),
            ("subspace", basis),
            ("remainder", basis),
            ("subspace-random", basis),
        )
        for arm, edit in zip(ARMS, settings, strict=True):
            h, _ = states(
                probe,
                text,
                (terminal,),
                alignment="fragment-end",
                interchange=(late, *edit),
            )
            edited, margin = outputs(h[0, 1].reshape_as(clean[1]))
            audit = compare(probe, native, edited, original_margin, margin)
            if arm == "full":
                assert audit == previous["tasks"][task]["treatments"]["late-swap"]
            del audit["greedy_tokens"]
            metrics[arm] = audit
            margins[arm] = margin
        interference = (
            margins["full"]
            - margins["rank-four"]
            - margins["remainder"]
            + original_margin
        )
        summaries[task] = {
            "pairs": len(delta),
            "rank_one_energy_fraction": float(
                (delta @ basis[:, :1]).square().sum() / energy
            ),
            "rank_four_energy_fraction": float(projected.square().sum() / energy),
            "finite_margin_composition_error_rms": float(
                interference.square().mean().sqrt()
            ),
            "full_margin_movement_rms": float(
                (margins["full"] - original_margin).square().mean().sqrt()
            ),
            "arms": metrics,
        }
        print(
            model,
            task,
            {k: v["fraction_donor_kl_closed"] for k, v in metrics.items()},
            flush=True,
        )
    return {"revision": probe.revision, "late_block": late, "tasks": summaries}


def main():
    parser = ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--write", action="store_true")
    group.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    prior = json.loads(PRIOR.read_bytes())["models"]
    result = {
        "format": "visuaml-local-query-instruction-subspace-v1",
        "models": {m: evaluate(m, prior[m]) for m in MODELS},
    }
    rendered = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.write:
        OUT.write_text(rendered, encoding="utf-8", newline="\n")
    if args.reload:
        assert json.loads(OUT.read_bytes()) == json.loads(rendered)
        print("Reproduced both native instruction subspace tests.")


if __name__ == "__main__":
    main()
