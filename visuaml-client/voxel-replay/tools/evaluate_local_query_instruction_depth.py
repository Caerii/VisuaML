"""Trace answer-versus-quote linear readouts across layer and token position."""

from argparse import ArgumentParser
from contextlib import ExitStack
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from evaluate_local_binding_adjoint import ANCHORS, token_ids
from evaluate_local_binding_interactions import BATCH, Probe
from evaluate_local_gpt2_query_sequence import GUARD_PROMPTS, task_data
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
    / "local-query-instruction-depth.json"
)
READOUTS = ("instruction-end", "fragment-end")
DELIMITER = "\nText:"
ALIGNED_POSITION = 48


def trials(fragments, styles):
    return [
        [prefix + DELIMITER + "\n" + text for prefix in pair]
        for pair in styles
        for text in fragments
    ]


@torch.no_grad()
def states(probe, texts, layers, *, paired=True, alignment=None, interchange=None):
    pieces = []
    token_ids = set()
    for start in range(0, len(texts), BATCH):
        group = texts[start : start + BATCH]
        rows = probe.tokenizer(
            group, padding=True, return_tensors="pt", return_offsets_mapping=True
        )
        offset = rows.pop("offset_mapping")
        final = rows["attention_mask"].sum(-1) - 1
        batch = torch.arange(len(final))
        positions = torch.arange(offset.shape[1])
        if paired:
            boundary = torch.tensor(
                [s.index(DELIMITER) + len(DELIMITER) for s in group]
            )
            valid = (offset[..., 1] > offset[..., 0]) & (
                offset[..., 1] <= boundary[:, None]
            )
            instruction = torch.where(valid, positions, -1).amax(-1)
            assert torch.all((instruction >= 0) & (instruction < final))
            token_ids.update(rows["input_ids"][batch, instruction].tolist())
        else:
            instruction = final
        if alignment is not None:
            target = instruction if alignment == "instruction-end" else final
            shift = ALIGNED_POSITION - target
            assert torch.all(shift >= 0)
            rows["position_ids"] = positions[None, :] + shift[:, None]
            assert torch.all(rows["position_ids"][batch, target] == ALIGNED_POSITION)
        captured = {}

        def callback(layer):
            def save(_, args):
                hidden = args[0]
                captured[layer] = torch.stack(
                    (hidden[batch, instruction], hidden[batch, final])
                ).double()

            return save

        with ExitStack() as scope:
            if interchange is not None:
                layer, kind, *subspace = interchange
                assert paired and alignment in READOUTS and len(group) % 2 == 0
                donor = batch ^ 1

                def patch(_, args):
                    hidden = args[0]
                    selected = hidden[batch, target]
                    assert torch.equal(
                        rows["input_ids"][batch, target],
                        rows["input_ids"][donor, target[donor]],
                    )
                    replacement = selected[donor]
                    if subspace:
                        basis = subspace[0]
                        delta = replacement.double() - selected.double()
                        component = (delta @ basis) @ basis.T
                        if kind == "remainder":
                            component = delta - component
                        if kind == "subspace-random":
                            generator = torch.Generator().manual_seed(321 + start)
                            noise = F.normalize(
                                torch.randn(
                                    selected.shape,
                                    generator=generator,
                                    dtype=torch.float64,
                                ),
                                dim=-1,
                            )
                            component = noise * component.norm(dim=-1, keepdim=True)
                        if kind == "subspace-match":
                            size = (delta @ subspace[1]).norm(dim=-1, keepdim=True)
                            component = (
                                component
                                * size
                                / component.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                            )
                        replacement = (selected.double() + component).to(selected.dtype)
                    elif kind == "random":
                        generator = torch.Generator().manual_seed(321 + start)
                        noise = F.normalize(
                            torch.randn(selected.shape, generator=generator), dim=-1
                        )
                        replacement = selected + noise * (replacement - selected).norm(
                            dim=-1, keepdim=True
                        )
                    edited = hidden.clone()
                    edited[batch, target] = replacement
                    return (edited, *args[1:])

                hook = probe.blocks[layer].register_forward_pre_hook(patch)
                scope.callback(hook.remove)
            for layer in layers:
                if layer == len(probe.blocks):
                    continue
                hook = probe.blocks[layer].register_forward_pre_hook(callback(layer))
                scope.callback(hook.remove)
            output = probe.model(**rows, use_cache=False)
            if len(probe.blocks) in layers:
                hidden = output.last_hidden_state
                captured[len(probe.blocks)] = torch.stack(
                    (hidden[batch, instruction], hidden[batch, final])
                ).double()
        pieces.append(torch.stack([captured[layer] for layer in layers]))
    return torch.cat(pieces, dim=2), token_ids


def dataset(probe, samples, layers, styles, count, center, alignment=None):
    result, ids = {}, set()
    for task, sample in samples.items():
        groups = trials(selected_text(probe, sample, count), styles)
        raw, observed = states(
            probe, [s for pair in groups for s in pair], layers, alignment=alignment
        )
        ids.update(observed)
        normalized = F.normalize(raw - center, dim=-1)
        result[task] = normalized.reshape(len(layers), 2, len(groups), 2, -1)
    assert len(ids) == 1
    return result, next(iter(ids))


def metrics(scores):
    a, b = scores.T
    across = a[:, None] - b[None, :]
    return {
        "correct_pairs": int(((a > 0) & (b <= 0)).sum()),
        "ordered_pairs": int((a > b).sum()),
        "ordered_auc": float(((across > 0).double() + 0.5 * (across == 0)).mean()),
        "answers_accepted": int((a > 0).sum()),
        "quotes_accepted": int((b > 0).sum()),
        "median_pair_difference": float((a - b).median()),
    }


def evaluate(model):
    probe = Probe(model)
    anchors = probe.head[token_ids(probe, ANCHORS)].double()
    train = {t: task_data(probe, t, "train", anchors) for t in TASKS}
    test = {t: task_data(probe, t, "test", anchors) for t in TASKS}
    width = len(probe.blocks)
    layers = (0, width // 4, width // 2, 3 * width // 4, width - 1)
    neutral, _ = states(probe, list(GUARD_PROMPTS), layers, paired=False)
    center = neutral.mean(dim=2, keepdim=True)
    fitted, fit_token = dataset(probe, train, layers, TRAIN, 8, center)
    held, held_token = dataset(probe, test, layers, TEST, 6, center)
    assert fit_token == held_token
    results = {}
    for i, layer in enumerate(layers):
        row = {}
        for j, key in enumerate(READOUTS):
            scores = {
                task: metrics(
                    evidence(
                        held[task][i, j],
                        fit_pairs(
                            torch.cat(
                                [
                                    rows[i, j]
                                    for source, rows in fitted.items()
                                    if source != task
                                ]
                            )
                        ),
                    )
                )
                for task in TASKS
            }
            row[key] = scores
        results[str(layer)] = row
    return {
        "revision": probe.revision,
        "delimiter_token_id": fit_token,
        "layers": results,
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
        print("Completed instruction trace", model, flush=True)
    result = {"format": "visuaml-local-query-instruction-depth-v1", "models": models}
    rendered = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.write:
        OUT.write_text(rendered, encoding="utf-8", newline="\n")
    if args.reload:
        assert json.loads(OUT.read_bytes()) == json.loads(rendered)
        print("Reproduced instruction readouts across positions and depths.")


if __name__ == "__main__":
    main()
