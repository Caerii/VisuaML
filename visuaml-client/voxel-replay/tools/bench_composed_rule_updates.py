"""Test whether edits to two learned lookups transfer to an unseen decision chain."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from bench_hybrid_delta_order import DOSE, clipped_predict, weakest_margin
from bench_hybrid_refinement_gate import OBJECTIVES, logits
from train_hybrid_editable_memory import HybridMemory, SEEDS, State, VALUES, episode
from visuaml.fast_weights.constraints import guarded_response_patch
from visuaml.fast_weights.operator_catalogue import CatalogueEntry, CatalogueIndex
from visuaml.fast_weights.version_index import SnapshotStore


SLOTS = 14
DRAWS = 192
TARGETS = (0, 2)
BYPASS = 1
CHAIN_GUARDS = (1, 3, 4, 5)
SHIFTS = (.65, 1.25, 1.60)
POLICIES = ("frozen", "ab", "ba", "source_select", "joint", "guarded_joint", "rebuild", "exact_store")


def trace(read, routing, start=0):
    """The router is shared by every arm. Only the source of each read differs."""
    branch_routes, terminal_routes = routing
    first = branch_routes[read(0)] if start == 0 else start
    terminal = terminal_routes[read(first)]
    return first, terminal, read(terminal)


def fixture(item, generator):
    first_labels = torch.randperm(VALUES, generator=generator).tolist()
    second_labels = torch.randperm(VALUES, generator=generator).tolist()
    branch_routes = [1 + first_labels.index(label) % 2 for label in range(VALUES)]
    terminal_routes = [3 + second_labels.index(label) % 3 for label in range(VALUES)]
    old = item.old.clone()
    old[0, 0] = first_labels[0]
    old[0, 1], old[0, 2] = second_labels[0], second_labels[1]
    old[0, 3:6] = torch.randperm(VALUES, generator=generator)[:3]
    new = old.clone()
    new[0, 0], new[0, 2] = first_labels[1], second_labels[2]
    routing = (branch_routes, terminal_routes)
    only_a = old.clone()
    only_a[0, 0] = new[0, 0]
    only_b = old.clone()
    only_b[0, 2] = new[0, 2]
    def action(labels):
        return trace(labels[0].tolist().__getitem__, routing)[-1]

    assert action(new) not in (action(only_a), action(only_b), action(old))
    return old, new, routing


def edit_order(model, source, labels, order):
    permutation = (*order, *(i for i in range(SLOTS) if i not in order))
    arranged = State(source.address[:, permutation], source.facts[:, permutation], source.recurrent)
    return model.edit(arranged, labels[:, permutation], len(order), DOSE)[0]


def joint_edit(source, labels, protected_slots):
    addresses = source.address[0].double().numpy()
    targets, guards = addresses[list(TARGETS)], addresses[list(protected_slots)]
    residual = F.one_hot(labels[0, list(TARGETS)], VALUES).double().numpy()
    residual -= targets @ source.recurrent[0].double().numpy()
    # Keep each requested write inside the same residual cap used by the
    # sequential editor, then cap the whole patch by its triangle-bound budget.
    residual /= np.maximum(1, np.linalg.norm(residual, axis=-1, keepdims=True) / DOSE)
    patch, evidence = guarded_response_patch(targets, guards, residual, 2 * DOSE)
    if patch is None:
        return torch.zeros_like(source.recurrent[0]), evidence
    assert evidence["guard_error"] < 1e-6
    return torch.tensor(patch, dtype=source.recurrent.dtype), evidence


def timed(counts, operation, time_field="seconds"):
    start = perf_counter()
    outcome = operation()
    counts[time_field] += perf_counter() - start
    return outcome


def choose_order(model, source, labels, ba):
    a, b = source.address[0, list(TARGETS)]
    x, y = F.one_hot(labels[0, list(TARGETS)], VALUES).float()
    delta = clipped_predict(source.recurrent[0], a, b, x, y)
    weights = model.delta.output_scale.exp() * (1 - model.attention_weight.sigmoid())
    queries = source.address[0]
    scores_ba = logits(model, source, queries, ba)
    scores_ab = scores_ba + weights * (queries @ delta)
    ab_wins = weakest_margin(scores_ab, labels[0]) > weakest_margin(scores_ba, labels[0])
    return ba + delta if bool(ab_wins) else ba


def serve(read, routing):
    return tuple(trace(read, routing, start) for start in (0, BYPASS, 2))


def score(actual_routes, read, wanted, routing, counts, stage, shift):
    actual, actual_bypass, actual_direct = actual_routes
    expected, expected_bypass, expected_direct = serve(wanted.__getitem__, routing)
    bypass = actual_bypass == expected_bypass
    exact_action = actual[-1] == expected[-1]
    exact_trace = actual == expected
    # Counterfactual diagnostics only. Serve has already completed, and
    # these interventions never feed back into a policy or a timed result.
    def substitute(slots):
        return trace(lambda slot: wanted[slot] if slot in slots else read(slot), routing) == expected

    counts.update({
        f"{stage}_requests": 1,
        f"{stage}_action": int(exact_action),
        f"{stage}_trace": int(exact_trace),
        f"{stage}_bypass": int(bypass),
        f"{stage}_direct_branch": int(actual_direct == expected_direct),
        f"{stage}_joint": int(exact_trace and bypass),
        f"{stage}_all_routes": int(exact_trace and bypass and actual_direct == expected_direct),
        f"{stage}_edited_slots": int(all(read(i) == wanted[i] for i in TARGETS)),
        f"{stage}_shift_{shift}_joint": int(exact_trace and bypass),
        f"{stage}_action_without_trace": int(exact_action and not exact_trace),
        f"{stage}_first_wrong": int(actual[0] != expected[0]),
        f"{stage}_second_wrong_after_correct_first": int(actual[0] == expected[0] and actual[1] != expected[1]),
        f"{stage}_terminal_wrong_after_correct_route": int(actual[:2] == expected[:2] and not exact_action),
        f"{stage}_rescued_by_first_oracle": int(not exact_trace and substitute((0,))),
        f"{stage}_rescued_by_second_oracle": int(not exact_trace and substitute((2,))),
        f"{stage}_rescued_by_both_oracles": int(not exact_trace and substitute(TARGETS)),
    })
    return exact_trace and bypass and actual_direct == expected_direct


def evaluate_stage(model, item, source, g, store, routing, labels, edits, counts, stage):
    wanted = labels[0].tolist()
    rebuilt = timed(counts["rebuild"], lambda: model.prefill(item.keys, labels, item.chart_a))
    for shift in SHIFTS:
        chart = shift * F.normalize(torch.randn(item.chart_b.shape, generator=g), dim=-1)
        queries = model.encode(item.keys, chart)[0]
        # Every neural arm reads only its own model state. The timing includes
        # its dense readout and the shared chain logic, with chart encoding shared.
        def model_read(state, offset):
            read = logits(model, state, queries, offset).argmax(-1).tolist().__getitem__
            return serve(read, routing), read

        successes = {}
        for arm, offset in edits.items():
            routes, read = timed(counts[arm], lambda: model_read(source, offset))
            successes[arm] = score(routes, read, wanted, routing, counts[arm], stage, shift)
        routes, read = timed(counts["rebuild"], lambda: model_read(
            rebuilt, torch.zeros_like(rebuilt.recurrent[0])))
        successes["rebuild"] = score(routes, read, wanted, routing, counts["rebuild"], stage, shift)
        for arm, passed in successes.items():
            counts[arm][f"{stage}_wins_vs_ab"] += int(passed and not successes["ab"])
            counts[arm][f"{stage}_losses_vs_ab"] += int(successes["ab"] and not passed)

        def exact_read():
            resolved = {}

            def lookup(slot):
                if slot not in resolved:
                    resolved[slot] = store.at(f"slot-{slot}", store.tick).payload["value"]
                return resolved[slot]

            return serve(lookup, routing), lookup
        routes, read = timed(counts["exact_store"], exact_read)
        score(routes, read, wanted, routing, counts["exact_store"], stage, shift)


@torch.no_grad()
def stream(model, item, g, counts):
    old, new, routing = fixture(item, g)
    store = SnapshotStore()
    for i, value in enumerate(old[0].tolist()):
        store.commit(f"slot-{i}", {"value": value})
    source = model.prefill(item.keys, old, item.chart_a)
    for i in TARGETS:
        store.commit(f"slot-{i}", {"value": int(new[0, i])})

    zeros = torch.zeros_like(source.recurrent[0])
    edits = {"frozen": zeros}
    edits["ab"] = timed(counts["ab"], lambda: edit_order(model, source, new, TARGETS))
    edits["ba"] = timed(counts["ba"], lambda: edit_order(model, source, new, TARGETS[::-1]))
    edits["source_select"] = timed(counts["source_select"], lambda: choose_order(
        model, source, new, edit_order(model, source, new, TARGETS[::-1])))
    for arm, guards in (("joint", ()), ("guarded_joint", CHAIN_GUARDS)):
        edits[arm], witness = timed(counts[arm], lambda: joint_edit(source, new, guards))
        rank_ok = witness["response_rank"] == len(TARGETS)
        counts[arm]["rank_deficient"] += int(not rank_ok)
        if rank_ok:
            counts[arm]["radius_limited"] += int(witness["requested_patch_norm"] > 2 * DOSE)
            counts[arm]["uncapped_norm_sum"] += witness["requested_patch_norm"]
            counts[arm]["response_error_sum"] += witness["response_error"]
    assert all(float(v.norm()) <= 2 * DOSE + 1e-6 for v in edits.values())
    evaluate_stage(model, item, source, g, store, routing, new, edits, counts, "pair")

    # The updated downstream rule remains current but becomes unreachable
    # from the main entry after rolling back only the first rule.
    store.rollback("slot-0", 1)
    restored = new.clone()
    restored[0, 0] = old[0, 0]
    for arm, delta in edits.items():
        if arm == "frozen":
            continue
        def restore():
            active = State(source.address, source.facts, source.recurrent + delta)
            return delta + edit_order(model, active, restored, (0,))
        edits[arm] = timed(counts[arm], restore)
    evaluate_stage(model, item, source, g, store, routing, restored, edits, counts, "rollback")


def run(checkpoint):
    torch.set_num_threads(1)
    weights = torch.load(checkpoint, weights_only=True, map_location="cpu")
    artifact = sha256(checkpoint.read_bytes()).hexdigest()
    totals, by_seed = {}, {}
    for objective in OBJECTIVES:
        totals[objective] = {arm: Counter() for arm in POLICIES}
        for seed in SEEDS:
            generator = torch.Generator().manual_seed(seed + 138903)
            model = HybridMemory().eval()
            model.load_state_dict(weights[f"{seed}:{objective}"])
            counts = {arm: Counter() for arm in POLICIES}
            for _ in range(DRAWS):
                stream(model, episode(generator, SLOTS, .65, batch=1), generator, counts)
            for stage in ("pair", "rollback"):
                exact = counts["exact_store"]
                assert exact[f"{stage}_all_routes"] == exact[f"{stage}_requests"]
                assert exact[f"{stage}_edited_slots"] == exact[f"{stage}_requests"]
            by_seed[f"{seed}:{objective}"] = counts
            for arm in POLICIES:
                totals[objective][arm].update(counts[arm])
    motifs = CatalogueIndex().extend([
        CatalogueEntry.create(f"delta.rule_chain.{objective}", "motif",
                              "Coupled edits in a conditional rule chain",
                              tags=("recurrent_delta", "rule_routing", "rollback", objective),
                              evidence={"artifact_sha256": artifact, "measurements": result,
                                        "scope": "neural reads composed by a fixed external router"})
        for objective, result in totals.items()
    ])
    return {"checkpoint_sha256": artifact, "tool_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "draws_per_checkpoint": DRAWS, "shifts": SHIFTS, "per_write_cap": DOSE,
            "totals": totals, "per_seed": by_seed, "motif_catalogue": motifs.as_dict()}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2, allow_nan=False) + "\n", encoding="utf8")
