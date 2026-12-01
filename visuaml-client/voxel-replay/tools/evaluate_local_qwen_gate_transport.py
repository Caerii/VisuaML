"""Test multiplicative gate identities and their downstream effects in local Qwen."""

from argparse import ArgumentParser
from contextlib import ExitStack
from dataclasses import dataclass, replace
import json
from pathlib import Path

import torch

from evaluate_local_binding_adjoint import ANCHORS, token_ids
from evaluate_local_binding_interactions import (
    BATCH,
    LABEL,
    Probe,
    causal_scores,
    quartets,
    slice_encoding,
)
from residual_suffix import ResidualSuffix, capture_suffix

OUT = (
    Path(__file__).resolve().parents[1] / "evidence" / "local-qwen-gate-transport.json"
)
LAYERS = (17, 21)
WIDTH = 64
SCALES = (0.125, 0.25, 0.5)
CONTROL_SCALE = SCALES[-1]
METHODS = ("score_selected", "magnitude", "random")


@dataclass(frozen=True)
class GateTape:
    suffix: ResidualSuffix
    clean: torch.Tensor
    down: torch.nn.Module
    residual: torch.Tensor
    gate: torch.Tensor
    up: torch.Tensor
    product: torch.Tensor

    @property
    def final_rows(self):
        return torch.arange(len(self.clean)), self.suffix.final

    def channels(self):
        return self.product[self.final_rows]

    def replace_columns(self, mask, left, right):
        index = self.final_rows
        a, b = self.gate[index], self.up[index]
        a = torch.where(mask, a * left, a)
        b = torch.where(mask, b * right, b)
        inputs = self.product.clone()
        inputs[index] = a * b
        branch = self.down(inputs)[index]
        hidden = self.suffix.hidden.clone()
        hidden[index] = self.residual + branch
        return inputs[index], branch, replace(self.suffix, hidden=hidden)


@torch.no_grad()
def capture(probe, rows, keys, layer):
    decoder = probe.blocks[layer]
    mlp = decoder.mlp
    captured = {}

    def before(key):
        def hook(_, args):
            captured[key] = args[0].detach()

        return hook

    def after(key):
        def hook(_, _args, out):
            captured[key] = out.detach()

        return hook

    with ExitStack() as scope:
        handles = (
            decoder.post_attention_layernorm.register_forward_pre_hook(
                before("residual")
            ),
            mlp.act_fn.register_forward_hook(after("gate")),
            mlp.up_proj.register_forward_hook(after("up")),
            mlp.down_proj.register_forward_pre_hook(before("product")),
        )
        for handle in handles:
            scope.callback(handle.remove)
        suffix, clean = capture_suffix(probe, rows, keys, layer)
    assert set(captured) == {"residual", "gate", "up", "product"}
    assert torch.equal(captured["gate"] * captured["up"], captured["product"])
    index = torch.arange(len(clean)), suffix.final
    assert torch.equal(
        captured["residual"][index] + mlp.down_proj(captured["product"])[index],
        suffix.hidden[index],
    )
    assert torch.equal(suffix.score(), clean)
    return GateTape(
        suffix,
        clean,
        mlp.down_proj,
        captured["residual"][index],
        captured["gate"],
        captured["up"],
        captured["product"],
    )


def blocks(probe, split, layer):
    encoding, keys = quartets(split, probe.tokenizer)
    for start in range(0, len(keys), BATCH):
        group = slice(start, start + BATCH)
        yield capture(probe, slice_encoding(encoding, group), keys[group], layer)


def largest(values):
    return torch.argsort(values, descending=True, stable=True)[:WIDTH]


def select_channels(probe, layer):
    importance, magnitude = [], []
    for tape in blocks(probe, "train", layer):
        zero = torch.zeros_like(tape.suffix.last_states)
        derivative = tape.suffix.gradient(zero)
        local = tape.channels().to(torch.float64)
        weights = tape.down.weight.detach().to(torch.float64)
        labels = LABEL.repeat(len(local) // len(LABEL))
        importance.append(labels[:, None] * local * (derivative @ weights))
        magnitude.append(local.abs() * weights.norm(dim=0))
    causal = torch.cat(importance).mean(dim=0)
    active = torch.cat(magnitude).mean(dim=0)
    generator = torch.Generator().manual_seed(97325 + layer)
    return {
        "score_selected": largest(causal),
        "magnitude": largest(active),
        "random": torch.randperm(len(causal), generator=generator)[:WIDTH],
    }


def margin_and_anchors(suffix, weights):
    state = suffix.final_activations().to(torch.float64)
    return (state * suffix.readout).sum(-1), state @ weights.T


def row_norm(values):
    return torch.linalg.vector_norm(values.to(torch.float64), dim=-1)


def causal_stats(values):
    return {key: float(torch.cat(rows).mean()) for key, rows in values.items()}


def relative_error(actual, expected):
    return row_norm(actual - expected) / row_norm(expected).clamp_min(1e-12)


@torch.inference_mode()
def live(probe, layer, channels, scales):
    decoder = probe.blocks[layer]
    encoding, keys = quartets("test", probe.tokenizer)
    margins = []
    for start in range(0, len(keys), BATCH):
        group = slice(start, start + BATCH)
        rows = slice_encoding(encoding, group)
        index = torch.arange(len(keys[group]))[:, None]
        final = rows["attention_mask"].sum(dim=1)[:, None] - 1

        def apply(multiplier):
            def hook(_, _args, values):
                changed = values.clone()
                changed[index, final, channels] *= multiplier
                return changed

            return hook

        with ExitStack() as scope:
            gate = decoder.mlp.act_fn.register_forward_hook(apply(scales[0]))
            scope.callback(gate.remove)
            up = decoder.mlp.up_proj.register_forward_hook(apply(scales[1]))
            scope.callback(up.remove)
            hidden = probe.model(**rows, use_cache=False).last_hidden_state
        direction = probe.head[keys[group, 0]] - probe.head[keys[group, 1]]
        margins.append(
            (hidden[index[:, 0], final[:, 0]].to(torch.float64) * direction).sum(-1)
        )
    return torch.cat(margins)


def new_metrics():
    return {
        name: []
        for name in (
            "scores",
            "predicted_changes",
            "audit_rms",
            "relative_mlpresidual",
            "local_relative_error",
        )
    }


@torch.no_grad()
def measure(tape, channels, weights, derivative, base):
    mask = torch.zeros(tape.product.shape[-1], dtype=torch.bool)
    mask[channels] = True
    product = tape.channels()
    projected = (
        product[:, channels].to(torch.float64)
        @ tape.down.weight[:, channels].to(torch.float64).T
    )
    clean_branch = tape.suffix.hidden[tape.final_rows] - tape.residual
    output = {}
    for scale in SCALES:
        current, branch, changed = tape.replace_columns(mask, 1 + scale, 1 - scale)
        observed = (current - product).to(torch.float64)
        expected = torch.zeros_like(observed)
        expected[:, channels] = -(scale**2) * product[:, channels].to(torch.float64)
        error = relative_error(observed, expected)
        assert float(error.max()) < 5e-5
        margins, audit = margin_and_anchors(changed, weights)
        delta = audit - base[1]
        centered = delta - delta.mean(dim=-1, keepdim=True)
        output[scale] = {
            "scores": margins,
            "predicted_changes": -(scale**2) * (derivative * projected).sum(dim=-1),
            "audit_rms": centered.square().mean(dim=-1).sqrt(),
            "relative_mlpresidual": row_norm(branch - clean_branch)
            / row_norm(clean_branch).clamp_min(1e-12),
            "local_relative_error": error,
        }
    return output, mask, projected


@torch.no_grad()
def control_measurements(tape, mask, projected, weights, base):
    scale = CONTROL_SCALE
    _, _, reverse = tape.replace_columns(mask, 1 - scale, 1 + scale)
    _, _, reciprocal = tape.replace_columns(mask, 1 + scale, 1 / (1 + scale))
    _, _, left = tape.replace_columns(mask, 1 + scale, 1)
    _, _, right = tape.replace_columns(mask, 1, 1 - scale)
    reverse_score, _ = margin_and_anchors(reverse, weights)
    reciprocal_score, _ = margin_and_anchors(reciprocal, weights)
    left_score, _ = margin_and_anchors(left, weights)
    right_score, _ = margin_and_anchors(right, weights)
    local_left = left.hidden[tape.final_rows].to(torch.float64)
    local_right = right.hidden[tape.final_rows].to(torch.float64)
    local_reverse = reverse.hidden[tape.final_rows].to(torch.float64)
    local_base = tape.suffix.hidden[tape.final_rows].to(torch.float64)
    interaction = local_reverse - local_left - local_right + local_base
    relative = relative_error(interaction, -(scale**2) * projected)
    return {
        "reverse": reverse_score,
        "reciprocal": reciprocal_score,
        "left": left_score,
        "right": right_score,
        "mixed_block_relative_error": relative,
    }


@torch.no_grad()
def match_residual_norms(tape, designs, weights):
    sizes = {name: row_norm(projection) for name, (_, projection) in designs.items()}
    common = CONTROL_SCALE**2 * torch.stack(tuple(sizes.values())).amin(dim=0)
    results = {}
    for name, (mask, _) in designs.items():
        scale = (
            (common / sizes[name].clamp_min(1e-12))
            .sqrt()[:, None]
            .to(tape.product.dtype)
        )
        _, _, changed = tape.replace_columns(mask, 1 + scale, 1 - scale)
        margins, _ = margin_and_anchors(changed, weights)
        actual = row_norm(
            changed.hidden[tape.final_rows] - tape.suffix.hidden[tape.final_rows]
        )
        mismatch = (actual - common).abs() / common.clamp_min(1e-12)
        assert float(mismatch.max()) < 0.002
        results[name] = {
            "margins": margins,
            "actual_norm": actual,
            "norm_relative_error": mismatch,
        }
    return results


def evaluate_layer(probe, layer):
    channels = select_channels(probe, layer)
    weights = probe.head[token_ids(probe, ANCHORS)].to(torch.float64)
    summaries = {name: {scale: new_metrics() for scale in SCALES} for name in METHODS}
    controls, scores = {}, []
    norm_matched = {name: {} for name in METHODS}
    for tape in blocks(probe, "test", layer):
        base = margin_and_anchors(tape.suffix, weights)
        assert torch.equal(base[0], tape.clean)
        derivative = tape.suffix.gradient(torch.zeros_like(tape.suffix.last_states))
        scores.append(base[0])
        designs = {}
        for method in METHODS:
            results, mask, projection = measure(
                tape, channels[method], weights, derivative, base
            )
            designs[method] = (mask, projection)
            for scale, stats in results.items():
                for field, value in stats.items():
                    summaries[method][scale][field].append(value)
            if method == "score_selected":
                for key, value in control_measurements(
                    tape, mask, projection, weights, base
                ).items():
                    controls.setdefault(key, []).append(value)
        for name, stats in match_residual_norms(tape, designs, weights).items():
            for key, value in stats.items():
                norm_matched[name].setdefault(key, []).append(value)
    clean = torch.cat(scores)
    methods = {}
    for method, bands in summaries.items():
        methods[method] = []
        for t in SCALES:
            stats = bands[t]
            score = torch.cat(stats["scores"])
            shift = score - clean
            predicted = torch.cat(stats["predicted_changes"])
            methods[method].append(
                {
                    "t": t,
                    **causal_scores(clean, score),
                    **causal_stats(
                        {
                            key: value
                            for key, value in stats.items()
                            if key not in ("scores", "predicted_changes")
                        }
                    ),
                    "mean_absolute_shift": float(shift.abs().mean()),
                    "mean_absolute_prediction_error": float(
                        (shift - predicted).abs().mean()
                    ),
                    "scores": score.tolist(),
                    "linear_effect": predicted.tolist(),
                }
            )
    matched = {}
    for name, fields in norm_matched.items():
        gathered = {key: torch.cat(values) for key, values in fields.items()}
        matched[name] = {
            **causal_scores(clean, gathered["margins"]),
            "mean_norm": float(gathered["actual_norm"].mean()),
            "max_relative_mismatch": float(gathered["norm_relative_error"].max()),
            "scores": gathered["margins"].tolist(),
        }
    combined = torch.tensor(
        methods["score_selected"][-1]["scores"], dtype=torch.float64
    )
    held = {key: torch.cat(value) for key, value in controls.items()}
    expected = live(
        probe, layer, channels["score_selected"], (1 + CONTROL_SCALE, 1 - CONTROL_SCALE)
    )
    assert torch.equal(combined, expected)
    mixed = combined + clean - held["left"] - held["right"]
    actual_combined = combined - clean
    overlap = torch.linalg.vector_norm(
        mixed - actual_combined
    ) / torch.linalg.vector_norm(actual_combined)
    return {
        "layer": layer,
        "prompts": len(clean),
        "clean": clean.tolist(),
        "selected_channels": {key: value.tolist() for key, value in channels.items()},
        "methods": methods,
        "norm_matched": matched,
        "controls": {
            "max_sign_swap_score_gap": float((combined - held["reverse"]).abs().max()),
            "max_reciprocal_score_gap": float((clean - held["reciprocal"]).abs().max()),
            "mixed_block_max_relative_error": float(
                held["mixed_block_relative_error"].max()
            ),
            "mixed_final_relative_difference": float(overlap),
            "full_hook_match": True,
        },
    }


def main():
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--reload", action="store_true")
    parser.add_argument(
        "--layer", type=int, choices=LAYERS, help="reload-check one block"
    )
    args = parser.parse_args()
    if args.layer is not None and not args.reload:
        parser.error("--layer requires --reload")
    selected_layers = LAYERS if args.layer is None else (args.layer,)
    torch.set_num_threads(8)
    probe = Probe("qwen")
    probe.model.requires_grad_(False)
    layers = []
    for layer in selected_layers:
        result = evaluate_layer(probe, layer)
        layers.append(result)
        print(
            layer,
            {
                key: [
                    (
                        arm["t"],
                        arm["changed_correct_original_to_donor"],
                        round(arm["mean_absolute_shift"], 5),
                        round(arm["mean_absolute_prediction_error"], 5),
                    )
                    for arm in rows
                ]
                for key, rows in result["methods"].items()
            },
            result["controls"],
            flush=True,
        )
    report = {
        "format": "visuaml-local-qwen-gate-transport-v1",
        "revision": probe.revision,
        "channels": WIDTH,
        "layers": layers,
    }
    encoded = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.write:
        OUT.write_text(encoded, encoding="utf-8", newline="\n")
    if args.reload:
        saved = json.loads(OUT.read_bytes())
        saved["layers"] = [
            row for row in saved["layers"] if row["layer"] in selected_layers
        ]
        assert json.loads(encoded) == saved
        print("Reproduced exact local gate and full-model transport measurements.")


if __name__ == "__main__":
    main()
