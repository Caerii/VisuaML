"""Learn a compact local adjoint correction and test donor-free score edits."""

from argparse import ArgumentParser
from dataclasses import replace
import json
from pathlib import Path

import torch

from evaluate_local_binding_gradients import PREVIOUS, measured_ns, unit
from evaluate_local_binding_interactions import (
    BATCH,
    LABEL,
    MODELS,
    Probe,
    causal_scores,
    quartets,
    role_basis,
    slice_encoding,
)
from residual_suffix import capture_suffix

OUT = Path(__file__).resolve().parents[1] / "evidence" / "local-binding-adjoint.json"
RANK = 16
AUXILIARY = (
    "book",
    "stone",
    "water",
    "tea",
    "cup",
    "rose",
    "apple",
    "door",
    "glass",
    "train",
    "river",
    "bread",
    "fish",
    "street",
    "light",
    "garden",
    "room",
    "clock",
    "plate",
    "piano",
    "house",
    "flower",
    "beach",
    "bottle",
    "shelf",
    "rain",
    "wood",
    "tree",
    "paper",
    "lake",
)
ANCHORS = (
    "city",
    "red",
    "song",
    "road",
    "table",
    "coffee",
    "hill",
    "boat",
    "moon",
    "key",
    "window",
    "desk",
    "dog",
    "train",
    "church",
    "fruit",
)


def token_ids(probe, words):
    ids = [
        probe.tokenizer.encode(" " + word, add_special_tokens=False) for word in words
    ]
    return list(dict.fromkeys(token[0] for token in ids if len(token) == 1))


def row_unit(x):
    return x / torch.clamp_min(x.norm(dim=-1, keepdim=True), 1e-12)


def norm_adjoint(norm, states, readout):
    """Local gradient if the remaining decoder were just its final normalization."""
    layer_norm = isinstance(norm, torch.nn.LayerNorm)
    centered = states - states.mean(dim=-1, keepdim=True) if layer_norm else states
    epsilon = norm.eps if layer_norm else norm.variance_epsilon
    scale = (centered.square().mean(dim=-1, keepdim=True) + epsilon).sqrt()
    z = centered / scale
    weights = readout.to(torch.float64) * norm.weight.detach().to(torch.float64)
    while z.ndim < weights.ndim:
        z, scale = z.unsqueeze(-2), scale.unsqueeze(-2)
    residual = weights - (weights * z).mean(dim=-1, keepdim=True) * z
    if layer_norm:
        residual -= weights.mean(dim=-1, keepdim=True)
    return residual / scale


def build_transport(pairs, regularization):
    design, targets = (torch.cat(rows, dim=0) for rows in zip(*pairs, strict=True))
    gram = design @ design.T
    gram.diagonal().add_(regularization)
    weights = torch.linalg.solve(gram, targets - design)
    # Store a rank-16 correction to the normalization-only gradient.
    left, singular, right = torch.linalg.svd(weights, full_matrices=False)
    return (design.T @ left[:, :RANK]) * singular[:RANK], right[:RANK]


def transport(direction, factors):
    left, right = factors
    return direction + direction @ left @ right


def batch_tapes(probe, data, layer):
    encoding, keys = data
    tapes = []
    for start in range(0, len(keys), BATCH):
        rows = slice(start, start + BATCH)
        tape, clean = capture_suffix(
            probe, slice_encoding(encoding, rows), keys[rows], layer
        )
        assert torch.equal(tape.score(), clean)
        tapes.append(tape)
    return tapes


def training_geometry(probe, tapes):
    states = torch.cat([tape.last_states for tape in tapes])
    basis, _ = role_basis(states)
    donor = states.reshape(-1, 2, states.shape[-1]).flip(1).reshape_as(states) - states
    relative = (donor @ basis).norm(dim=1) / states.norm(dim=1)
    budget = float(torch.median(relative))
    tokens = torch.tensor(token_ids(probe, AUXILIARY))
    assert len(tokens) >= 20
    rng = torch.Generator().manual_seed(84025)
    natural, augmented = [], []
    for tape in tapes:
        x = tape.last_states
        zero = torch.zeros_like(x)
        base = unit(norm_adjoint(tape.norm, x, tape.readout))
        natural.append((base, unit(tape.gradient(zero))))
        for _ in range(4):
            indices = torch.randint(len(tokens), (len(x),), generator=rng)
            offsets = torch.randint(1, len(tokens), (len(x),), generator=rng)
            other = (indices + offsets) % len(tokens)
            weights = probe.head[tokens[indices]] - probe.head[tokens[other]]
            direction = unit(norm_adjoint(tape.norm, x, weights))
            g = replace(tape, readout=weights).gradient(zero)
            augmented.append((direction, unit(g)))
    return budget, natural, augmented


def aimed(direction, tape, budget):
    labels = LABEL.repeat(len(tape.last_states) // 4)
    return (
        -labels[:, None]
        * row_unit(direction)
        * budget
        * tape.last_states.norm(dim=1, keepdim=True)
    )


def select_lambda(dev, pairs, budget):
    choices = {}
    for regularization in (0.04, 0.2, 1.0):
        factors = build_transport(pairs, regularization)
        scores = []
        for tape in dev:
            direction = unit(norm_adjoint(tape.norm, tape.last_states, tape.readout))
            edit = aimed(transport(direction, factors), tape, budget)
            label = LABEL.repeat(len(direction) // 4)
            scores.append((label * (tape.score() - tape.score(edit))).mean().item())
        choices[regularization] = (sum(scores) / len(scores), factors)
    best = max(choices, key=lambda lam: choices[lam][0])
    return (
        best,
        choices[best][1],
        {str(lam): score for lam, (score, _) in choices.items()},
    )


def project_away(direction, protected):
    """Project away the empirical right-singular space of the protected readouts."""
    _, singular, rows = torch.linalg.svd(protected, full_matrices=False)
    selected = singular > singular[:, :1] * 1e-10
    coefficients = (rows @ direction[:, :, None]).squeeze(-1) * selected
    return direction - (coefficients[:, None, :] @ rows).squeeze(1)


def evaluate_model(alias, old):
    layer = old["selected_zero_based_block"]
    probe = Probe(alias)
    probe.model.requires_grad_(False)
    train, dev, test = (
        quartets(split, probe.tokenizer) for split in ("train", "development", "test")
    )
    train_tokens = set(train[1].flatten().tolist()) | set(token_ids(probe, AUXILIARY))
    assert not train_tokens.intersection(test[1].flatten().tolist())
    budget, natural, augmented = training_geometry(
        probe, batch_tapes(probe, train, layer)
    )
    dev_tapes = batch_tapes(probe, dev, layer)
    fitted = {}
    settings = {}
    for arm, pairs in (
        ("train_names", natural),
        ("trained_transport", natural + augmented),
    ):
        regularization, factors, scores = select_lambda(dev_tapes, pairs, budget)
        fitted[arm] = factors
        settings[arm] = {
            "lambda": regularization,
            "development": scores,
            "training_gradients": sum(len(x) for x, _ in pairs),
        }
    anchors = token_ids(probe, ANCHORS)
    weights = probe.head[anchors].to(torch.float64)
    assert len(anchors) >= 12 and not set(anchors).intersection(
        test[1].flatten().tolist()
    )
    centered = weights - weights.mean(dim=0, keepdim=True)
    values = {1.0: {}, 0.5: {}}
    baselines = []
    cached_edits = []
    cached_scores = []
    for batch, tape in enumerate(batch_tapes(probe, test, layer)):
        x = tape.last_states
        base = unit(norm_adjoint(tape.norm, x, tape.readout))
        calibrated = transport(base, fitted["trained_transport"])
        protected_base = row_unit(
            norm_adjoint(tape.norm, x, centered[None].expand(len(x), -1, -1))
        )
        protected = transport(protected_base, fitted["trained_transport"])
        variants = {
            "raw_output_weights": tape.readout,
            "normalization_only": base,
            "train_names": transport(base, fitted["train_names"]),
            "trained_transport": calibrated,
            "anchor_guarded_normalization": project_away(base, protected_base),
            "anchor_guarded_transport": project_away(calibrated, protected),
            "actual_gradient": tape.gradient(torch.zeros_like(x)),
        }
        if batch == 0:
            zero = torch.zeros_like(x)
            timing = {
                "normalization_and_transport_ns": measured_ns(
                    lambda: transport(
                        unit(norm_adjoint(tape.norm, x, tape.readout)),
                        fitted["trained_transport"],
                    ),
                    11,
                ),
                "suffix_backward_ns": measured_ns(lambda: tape.gradient(zero), 5),
                "batch": len(x),
            }
        baseline = tape.score()
        before = tape.final_activations().to(torch.float64)
        baselines.append(baseline)
        for scale, measured in values.items():
            for name, direction in variants.items():
                edit = aimed(direction, tape, scale * budget)
                after = tape.final_activations(edit).to(torch.float64)
                margin = (after * tape.readout).sum(dim=-1)
                collateral = (after - before) @ centered.T
                if name == "trained_transport" and scale == 1:
                    cached_edits.append(edit)
                    cached_scores.append(margin)
                measured.setdefault(name, []).append(
                    (margin, collateral.square().mean(dim=1).sqrt())
                )
    clean = torch.cat(baselines)
    live, _ = probe.run(*test, edit_layer=layer, edits=torch.cat(cached_edits))
    max_gap = float((live - torch.cat(cached_scores)).abs().max())
    assert max_gap == 0
    restored, _ = probe.run(*test)
    assert torch.equal(restored, clean)

    def summarize(measured):
        effects = {}
        for name, chunks in measured.items():
            margin, collateral = (torch.cat(rows) for rows in zip(*chunks, strict=True))
            effects[name] = {
                **causal_scores(clean, margin),
                "mean_centered_anchor_rms": float(collateral.mean()),
                "scores": margin.tolist(),
                "anchor_rms": collateral.tolist(),
            }
        return effects

    return {
        "revision": probe.revision,
        "layer": layer,
        "relative_norm_budget": budget,
        "anchor_ids": anchors,
        "settings": settings,
        "held_out_rows": len(clean),
        "clean_scores": clean.tolist(),
        "exact_full_hook_gap": max_gap,
        "clean_replay_restored_bitwise": True,
        "effects": summarize(values[1.0]),
        "half_budget_effects": summarize(values[0.5]),
        "timing": timing,
    }


def comparable(report):
    return {
        **report,
        "models": {
            name: {key: value for key, value in row.items() if key != "timing"}
            for name, row in report["models"].items()
        },
    }


def main():
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--reload", action="store_true")
    opts = parser.parse_args()
    torch.set_num_threads(8)
    prior = json.loads(PREVIOUS.read_text(encoding="utf-8"))["models"]
    report = {
        "format": "visuaml-local-binding-adjoint-v1",
        "rank": RANK,
        "torch": str(torch.__version__),
        "threads": torch.get_num_threads(),
        "models": {},
    }
    for name in MODELS:
        row = evaluate_model(name, prior[name])
        report["models"][name] = row
        print(
            name,
            row["relative_norm_budget"],
            {
                arm: (
                    data["changed_correct_original_to_donor"],
                    data["mean_centered_anchor_rms"],
                )
                for arm, data in row["effects"].items()
            },
            flush=True,
        )
    if opts.write:
        OUT.write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
    if opts.reload:
        assert comparable(json.loads(OUT.read_text(encoding="utf-8"))) == comparable(
            report
        )
        print("Reproduced both donor-free intervention comparisons.")


if __name__ == "__main__":
    main()
