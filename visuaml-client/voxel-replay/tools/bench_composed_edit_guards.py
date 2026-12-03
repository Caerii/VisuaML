"""Compare signed compositional guard bounds on Qwen and trained hybrid traces."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import file_digest
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import torch
from transformers.models.qwen3_5.modeling_qwen3_5 import torch_recurrent_gated_delta_rule

from train_hybrid_editable_memory import SEEDS, HybridMemory, episode
from visuaml.fast_weights import multi_query_edit
from visuaml.fast_weights.edit_composition import certify_guard_rows, transport_rank_one
from visuaml.fast_weights.operator_catalogue import CatalogueEntry, CatalogueIndex


def kernel(keys, values, keep, beta, queries, initial, times, left, right):
    """Run the packaged FP32 recurrence step in its own tensor implementation."""
    def native(x):
        return torch.as_tensor(x, dtype=torch.float32)

    state = native(initial)[None, None]
    output = []
    for i, (key, value, a, b, query) in enumerate(zip(keys, values, keep, beta, queries, strict=True)):
        for index in np.flatnonzero(times == i):
            state = state + torch.outer(native(left[index]), native(right[index]))
        query = native(query * np.sqrt(keys.shape[1]))[None, None, None]
        out, state = torch_recurrent_gated_delta_rule(
            query, native(key)[None, None, None], native(value)[None, None, None],
            native([[np.log(a) if a > 0 else -np.inf]]).unsqueeze(-1),
            native([[b]]).unsqueeze(-1), state, True)
        output.append(out.reshape(-1).double().numpy())
    return np.stack(output)


def least_norm_inequalities(normals, lower):
    """Solve the tiny three-constraint quadratic problem by active subsets."""
    if np.all(lower <= 0):
        return np.zeros(normals.shape[1])
    best = None
    for count in range(1, len(lower) + 1):
        for active in combinations(range(len(lower)), count):
            selected = list(active)
            point, *_ = np.linalg.lstsq(normals[selected], lower[selected], rcond=1e-9)
            if np.all(normals @ point >= lower - 1e-9):
                if best is None or np.linalg.norm(point) < np.linalg.norm(best):
                    best = point
    return best


def plan_guards(clean, coefficients, scale, amplitude, replay):
    """Plan opposing factors before the intervention using three declared reads."""
    t, classes = clean.shape
    guards = [t // 3, t - 2]
    target = t - 1
    order = np.argsort(clean[target])
    desired = int(order[-2])
    gap = float(clean[target, order[-1]] - clean[target, desired])
    demand = np.zeros((3, classes))
    demand[-1, desired] = max(1.2 * gap, 1e-4)
    read_map = coefficients[guards + [target]] * scale
    guarded, rank, residual = multi_query_edit(read_map, demand)
    unconstrained, _, _ = multi_query_edit(read_map[-1:], demand[-1:])
    winners = clean.argmax(-1)
    normals, lower = [read_map[-1]], [demand[-1, desired]]
    for i, token in enumerate(guards):
        if winners[token] != desired:
            normals.append(-read_map[i])
            lower.append(clean[token, desired] - clean[token, winners[token]] + 1e-6)
        else:
            normals.append(read_map[i])
            lower.append(np.sort(clean[token])[-2] - clean[token, desired] + 1e-6)
    weights = least_norm_inequalities(np.stack(normals), np.asarray(lower))
    margins = None
    if weights is not None:
        margins = np.zeros_like(demand)
        margins[:, desired] = weights
    budget = float(2 * amplitude)
    others = [i for i in range(t) if i not in (*guards, target)]
    arms = {}
    for name, result in (("joint_constraints", guarded), ("winner_constraints", margins), ("target_only", unconstrained)):
        if result is None:
            arms[name] = {"feasible_linear_system": False}
            continue
        dose = float(np.linalg.norm(result))
        patch = result * (budget / dose) if dose > budget else result
        output = replay(patch)
        exact = output.argmax(-1)
        arms[name] = {"feasible_linear_system": True, "unclipped_norm": dose, "clipped": dose > budget,
                      "target_exact": int(exact[target]) == desired,
                      "guard_exact": bool(np.all(exact[guards] == winners[guards])),
                      "guard_max_score_change": float(np.max(np.abs(output[guards] - clean[guards]))),
                      "unfitted_reads": len(others),
                      "unfitted_preserved": int(np.count_nonzero(exact[others] == winners[others]))}
    return {"guard_steps": guards, "target_step": target, "rank": rank, "linear_residual": residual,
            "budget": budget, "arms": arms}


def compare(data, rng):
    keys, values, keep, beta, queries, initial, bias, read_scale = data
    empty = np.empty(0, dtype=np.int64)
    clean = kernel(keys, values, keep, beta, queries, initial, empty, [], []) * read_scale + bias
    winners = clean.argmax(axis=-1)
    times = np.array([0, len(keys)//3, len(keys)//2])
    left = np.stack((queries[times[0]], keys[times[1]], queries[times[2]])).copy()
    left /= np.maximum(np.linalg.norm(left, axis=1, keepdims=True), 1e-12)
    draws = rng.normal(size=(3, values.shape[-1]))
    draws /= np.linalg.norm(draws, axis=-1, keepdims=True)
    # Set a common perturbation scale from clean margins for a nontrivial diagnostic.
    rank = np.sort(clean, axis=-1)
    margin = float(np.median(rank[:, -1] - rank[:, -2]))
    influence = transport_rank_one(keys, keep, beta, queries, times, left, draws).coefficients
    amplitude = float(max(margin, 1e-6) / max(np.median(np.abs(influence)) * read_scale, 1e-8))
    random = amplitude * draws
    # Opposing writes are constructed using a known final read address. These are
    # positive controls for cancellation, not examples of discovering a future read.
    pair = np.stack((draws[0], -draws[0], draws[0])) * amplitude
    if abs(influence[-1, 1]) > 1e-8:
        pair[1] = -pair[0] * influence[-1, 0] / influence[-1, 1]
    pair[2] = 0.
    results = []
    for mode, right in (("random", random), ("opposing", pair)):
        native = kernel(keys, values, keep, beta, queries, initial, times, left, right) * read_scale + bias
        residual = transport_rank_one(keys, keep, beta, queries, times, left, right * read_scale)
        error = float(np.max(np.abs(native - (clean + residual.output_shift))))
        unsigned = np.abs(residual.coefficients) @ np.abs(right * read_scale).max(axis=1)
        # Fixed replay cushion from inputs and pre-edit trajectory, evaluated
        # separately from the measured discrepancy. It is an empirical policy.
        cushion = 16 * np.finfo(np.float32).eps * len(keys) * (1 + np.max(np.abs(clean)) + unsigned.max())
        if 2 * error > cushion:
            raise AssertionError("Independent kernel exceeded the declared numerical cushion.")
        cert = certify_guard_rows(clean, winners, residual, tolerance=cushion)
        actual = native.argmax(-1) == winners
        for name in ("separate", "composed", "target_specific"):
            if np.any(cert[name] & ~actual):
                raise AssertionError(f"{name} check disagreed with the independent kernel beyond its error cushion.")
        if np.any(cert["separate"] & ~cert["composed"]) or np.any(cert["composed"] & ~cert["target_specific"]):
            raise AssertionError("The certificate hierarchy is inconsistent.")
        single = kernel(keys, values, keep, beta, queries, initial, times[:1], left[:1], right[:1]) * read_scale + bias
        results.append({"condition": mode, "reads": len(keys), "preserved": int(actual.sum()),
                        **{f"{label}_certified": int(cert[label].sum())
                           for label in ("separate", "composed", "target_specific")},
                        "final_single_preserved": bool(single[-1].argmax() == winners[-1]),
                        "final_combined_preserved": bool(actual[-1]), "numeric_error": error,
                        "cushion": float(cushion), "nominal_scale": amplitude})
    plan = plan_guards(clean, influence, read_scale, amplitude,
                       lambda r: kernel(keys, values, keep, beta, queries, initial, times, left, r)
                       * read_scale + bias)
    return clean, results, plan


def qwen_tapes(path, rng):
    with np.load(path, allow_pickle=False) as source:
        names = sorted(key.removesuffix("_query") for key in source.files if key.endswith("_query"))
        for name in names:
            query, key, value, retain, strength, pre, reads = (
                source[f"{name}_{field}"].astype(np.float64)
                for field in ("query", "key", "value", "retention", "strength", "pre", "read"))
            if len(key) < 5:
                continue
            base, evidence, plan = compare((key, value, retain, strength, query, pre[0], 0., 1.), rng)
            matches = torch.from_numpy(base).to(torch.bfloat16).float().numpy()
            yield {"trace": name, "family": "qwen_native_head_recording",
                   "native_clean_read_max_error": float(np.max(np.abs(matches - reads))),
                   "arms": evidence, "planned": plan}


@torch.no_grad()
def hybrid_tapes(path, rng):
    checkpoints = torch.load(path, map_location="cpu", weights_only=True)
    for seed in SEEDS:
        g = torch.Generator().manual_seed(seed + 47001)
        items = [episode(g, 14, .65 + .1 * i, batch=1) for i in range(10)]
        for training in ("recall", "local", "cross_context"):
            model = HybridMemory().eval()
            model.load_state_dict(checkpoints[f"{seed}:{training}"])
            for i, item in enumerate(items):
                a = model.prefill(item.keys, item.old, item.chart_a)
                q = model.encode(item.keys, item.chart_b)
                t = item.keys.shape[-1]
                logit_scale = model.delta.output_scale.exp()
                alpha = model.attention_weight.sigmoid()
                unrolled = [((model.temperature.exp() * (q[:, j:j+1] @ a.address[:, :j+1].transpose(-1, -2))).softmax(-1)
                             @ a.facts[:, :j+1]).view(-1) for j in range(t)]
                bias = (logit_scale * alpha * torch.stack(unrolled)).numpy()
                value = a.facts[0].numpy()
                keys, queries = a.address[0].numpy(), q[0].numpy()
                beta = np.full(t, float(model.delta.write_logits[1].sigmoid()))
                clean, result, plan = compare((keys, value, np.ones(t), beta, queries,
                    np.zeros((keys.shape[1], value.shape[1])), bias, float(logit_scale * (1-alpha))), rng)
                direct = float(logit_scale * (1-alpha)) * (q[:, -1:] @ a.recurrent).view(-1).numpy() + bias[-1]
                yield {"trace": f"{seed}:{training}:{i}", "family": training,
                       "native_clean_read_max_error": float(np.max(np.abs(clean[-1] - direct))),
                       "arms": result, "planned": plan}


def catalogue(rows, hashes):
    groups = defaultdict(Counter)
    fitted = defaultdict(Counter)
    for row in rows:
        for arm in row["arms"]:
            groups[row["family"], arm["condition"]].update(
                {name: value for name, value in arm.items() if isinstance(value, (int, bool))})
            groups[row["family"], arm["condition"]]["traces"] += 1
        for name, arm in row["planned"]["arms"].items():
            met = fitted[row["family"], name]
            met["traces"] += 1
            met["joint"] += int(arm.get("target_exact", False) and arm.get("guard_exact", False))
            met["clipped"] += int(arm.get("clipped", False))
    entries = []
    for (family, intervention), totals in sorted(groups.items()):
        entries.append(CatalogueEntry.create(
            f"composed_rank_one_guards.{family}.{intervention}", "motif", "Signed composition of recurrent writes",
            tags=("recurrent_delta", "rank_one", "guard_certificate", family, intervention),
            evidence={"gating": "recorded operators held fixed", "kernel": "torch_recurrent_gated_delta_rule",
                      "proof_scope": "integer lower-bound and shared-drive guard logic",
                      "input_artifact_sha256": hashes["native" if family.startswith("qwen") else "hybrid"],
                      "counts": dict(totals)}))
    for (family, plan), totals in sorted(fitted.items()):
        entries.append(CatalogueEntry.create(
            f"planned_rank_one_guards.{family}.{plan}", "motif", "Multi-time readout-constrained write",
            tags=("recurrent_delta", "rank_one", "planned_edit", family, plan),
            evidence={"gating": "recorded operators held fixed", "method": "least-norm factor solve",
                      "cap_rule": "twice the scale set by the clean margin and pre-edit coefficients",
                      "input_artifact_sha256": hashes["native" if family.startswith("qwen") else "hybrid"],
                      "counts": dict(totals)}))
    index = CatalogueIndex().extend(entries)
    assert len(index.with_tags("guard_certificate", "opposing")) == len(groups)//2
    return index.as_dict()


def run(args):
    torch.set_num_threads(1)
    rng = np.random.default_rng(870244)
    rows = [*qwen_tapes(args.native, rng), *hybrid_tapes(args.hybrid, rng)]
    hashes = {}
    for name in ("native", "hybrid"):
        with getattr(args, name).open("rb") as stream:
            hashes[name] = file_digest(stream, "sha256").hexdigest()
    return {"artifact_sha256": hashes, "seed": 870244, "rows": rows,
            "motif_catalogue": catalogue(rows, hashes)}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("native", "hybrid", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8")
