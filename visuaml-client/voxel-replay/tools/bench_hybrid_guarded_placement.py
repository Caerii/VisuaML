"""Test the nonexpansive placement law and its limits across trained hybrids."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from train_hybrid_editable_memory import HybridMemory, SEEDS, episode
from visuaml.fast_weights.algebra import protected_edit, transition
from visuaml.fast_weights.operator_catalogue import CatalogueEntry, CatalogueIndex


EPISODES = 64
SEED_OFFSET = 823771
DOSE = .8
EARLY = 5
READS = 4
OBJECTIVES = ("recall", "local", "cross_context")


def replay(state, keys, values, beta):
    """Independent Torch state update, including the actual background values."""
    for key, value in zip(keys, values, strict=True):
        state = state + beta * torch.outer(key, value - key @ state)
    return state


def pullback(queries, keys, beta):
    for key in keys[::-1]:
        queries = np.stack([transition(q, key, 1., beta) for q in queries])
    return queries


def planned(queries, contrast):
    record = protected_edit(queries[0], contrast, queries[1:])
    if record.matrix is None:
        return np.zeros((queries.shape[1], len(contrast))), 0.
    return DOSE * record.matrix / np.linalg.norm(record.matrix), record.residual_address


def measure(model, item, metrics):
    state = model.prefill(item.keys, item.old, item.chart_a)
    keys, values = state.address[0], state.facts[0]
    beta = float(model.delta.write_logits[1].sigmoid())
    q = keys[:READS]
    fresh = model.encode(item.keys, item.chart_b)[0, :READS]
    early_state = replay(torch.zeros_like(state.recurrent[0]), keys[:EARLY], values[:EARLY], beta)
    full = replay(early_state, keys[EARLY:], values[EARLY:], beta)
    torch.testing.assert_close(full, state.recurrent[0], rtol=1e-5, atol=1e-6)
    contrast = np.zeros(values.shape[1])
    desired, old = (int(x[0, 0]) for x in (item.replacements, item.old))
    contrast[desired], contrast[old] = 1., -1.
    contrast /= np.linalg.norm(contrast)
    early_q = pullback(q.double().numpy(), keys[EARLY:].double().numpy(), beta)
    late_q = q.double().numpy()
    early, early_gain = planned(early_q, contrast)
    late, late_gain = planned(late_q, contrast)
    if late_gain + 1e-8 < early_gain:
        raise AssertionError("A nonexpansive suffix reduced attainable late gain.")
    early_torch = torch.as_tensor(early, dtype=full.dtype)
    late_torch = torch.as_tensor(late, dtype=full.dtype)
    early_out = replay(early_state + early_torch, keys[EARLY:], values[EARLY:], beta)
    late_out = full + late_torch
    carried = early_out - full
    metrics["episodes"] += 1
    metrics["late_unrestricted_direction_gain_higher"] += late_gain > early_gain + 1e-6
    metrics["early_gain_sum"] += early_gain
    metrics["late_gain_sum"] += late_gain
    # Restrict each placement to the local key direction. The spaces now differ.
    fixed_early = abs(float(early_q[0] @ keys[0].double().numpy()))
    fixed_late = abs(float(late_q[0] @ keys[-1].double().numpy()))
    metrics["late_local_key_gain_lower"] += fixed_late < fixed_early - 1e-6
    metrics["transport_error_max"] = max(metrics["transport_error_max"],
        abs(float(q[0] @ carried @ torch.as_tensor(contrast, dtype=full.dtype)) - DOSE * early_gain))
    metrics["guard_error_max"] = max(metrics["guard_error_max"],
        float((q[1:] @ carried).abs().max()), float((q[1:] @ late_torch).abs().max()))
    if float(carried.norm()) > DOSE + 1e-5:
        raise AssertionError("Realized transport exceeded the early norm budget.")
    if metrics["transport_error_max"] > 1e-5 or metrics["guard_error_max"] > 1e-5:
        raise AssertionError("Transport or fixed-chart guards disagree with the native readout.")
    read_scale = float(model.delta.output_scale.exp())
    alpha = float(model.attention_weight.sigmoid())
    temperature = float(model.temperature.exp())
    for chart, queries in (("fit", q), ("fresh", fresh)):
        attn = (temperature * queries @ keys.T).softmax(-1) @ values
        def logits(s):
            return read_scale * (alpha * attn + (1 - alpha) * (queries @ s))
        clean = logits(full).argmax(-1)
        eligible = bool(torch.equal(clean, item.old[0, :READS]))
        metrics[f"{chart}_eligible"] += eligible
        for name, edited in (("early", early_out), ("late", late_out)):
            prediction = logits(edited).argmax(-1)
            target = int(prediction[0]) == desired
            guards = torch.equal(prediction[1:], clean[1:])
            metrics[f"{chart}_{name}_joint"] += target and guards
            metrics[f"{chart}_{name}_eligible_joint"] += eligible and target and guards


@torch.no_grad()
def run(checkpoint):
    torch.set_num_threads(1)
    weights = torch.load(checkpoint, weights_only=True, map_location="cpu")
    artifact_sha = sha256(checkpoint.read_bytes()).hexdigest()
    totals, per_seed = {kind: Counter() for kind in OBJECTIVES}, {}
    for objective in OBJECTIVES:
        for seed in SEEDS:
            model = HybridMemory().eval()
            model.load_state_dict(weights[f"{seed}:{objective}"])
            generator = torch.Generator().manual_seed(seed + SEED_OFFSET)
            metrics = Counter()
            for i in range(EPISODES):
                measure(model, episode(generator, 14, (0.65, 1.25)[i % 2], batch=1), metrics)
            per_seed[f"{seed}:{objective}"] = dict(metrics)
            for name, value in metrics.items():
                if name.endswith("_max"):
                    totals[objective][name] = max(totals[objective][name], value)
                else:
                    totals[objective][name] += value
    entries = CatalogueIndex().extend([
        CatalogueEntry.create(f"delta_guarded_placement.{objective}", "motif",
                              "Late write with transported guard constraints",
                              tags=("recurrent_delta", "edit_placement", "guarded_reachability", objective),
                              evidence={"model_sha256": artifact_sha, "metrics": dict(result),
                                        "dose": DOSE, "scope": "fixed recurrent suffix and declared query chart"})
        for objective, result in totals.items()
    ])
    return {"artifact_sha256": artifact_sha, "tool_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "seed_offset": SEED_OFFSET, "dose": DOSE,
            "early_after_records": EARLY, "guard_reads": READS-1, "per_seed": per_seed,
            "totals": {name: dict(result) for name, result in totals.items()},
            "motif_catalogue": entries.as_dict()}


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.write_text(json.dumps(run(a.checkpoint), indent=2, allow_nan=False) + "\n", encoding="utf8")
