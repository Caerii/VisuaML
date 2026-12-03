"""Continue X6/X7 with versioned changes, fresh charts, and a rank-one guard certificate."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import torch
import wasmtime

from train_hybrid_editable_memory import DOSES, SEEDS, VALUES, Episode, HybridMemory, State, episode
from visuaml.fast_weights.version_index import SnapshotStore
from wasm_tensor_memory import Transaction, compile_plan, execute, fit_hypernetwork


DELETED = VALUES - 1
TRIALS = 40


def replacement(old, advance):
    return (old + advance) % DELETED


def set_value(store, slot, base, value):
    field = f"item-{slot}"
    head = store.at(field, store.tick)
    if head.revision != base:
        return False
    if value == DELETED:
        store.tombstone(field)
    else:
        store.commit(field, {"value": value})
    return True


def current(store, keys):
    versions = [store.at(f"item-{j}", store.tick) for j in range(keys)]
    return torch.tensor([[DELETED if r.tombstone else r.payload["value"] for r in versions]])


def edited(state, offset, indices):
    return State(state.address[:, indices], state.facts[:, indices], state.recurrent + offset)


class Update(Transaction):
    """Reuse the X7 typed transaction on one versioned slot and two recipient charts."""
    def __init__(self, model, net, item, source, fresh, installed, slot, want):
        permutation = [slot] + [i for i in range(item.keys.shape[-1]) if i != slot]
        self.model, self.net, self.writes = model, net, 1
        self.item = Episode(item.keys[:, permutation], item.old[:, permutation], want[:, permutation],
                            item.chart_a[:, permutation], item.chart_b[:, permutation])
        self.a = edited(source, installed, permutation)
        self.b = edited(fresh, installed, permutation)
        self.want = want[:, permutation]
        self.attempts = []
        self.seen = set()
        self.candidate = None
        self.installed = None
        self.hyper_call = None


def certify_rank_one(model, source, reader, slot, target, cap, guards):
    """Check a sufficient mask for guard preservation from the exact rank-one update."""
    address = source.address[:, slot]
    current = (source.address[:, slot:slot+1] @ source.recurrent).squeeze(1)
    residual = torch.nn.functional.one_hot(target, VALUES).float() - current
    residual = residual / (residual.norm(dim=-1, keepdim=True) / cap).clamp_min(1)
    delta = address[:, :, None] * residual[:, None, :]
    old = model.logits(reader)
    changed = model.logits(reader, delta)
    strength = model.delta.output_scale.exp() * (1 - model.attention_weight.sigmoid())
    alignment = (reader.address @ address[:, :, None]).squeeze(-1).abs()
    # A rank-one edit changes each logit difference by at most this range.
    bound = strength * alignment * (residual.amax(-1) - residual.amin(-1))[:, None]
    original = old.argmax(-1)
    margin = old.topk(2, dim=-1).values.diff(dim=-1).squeeze(-1).neg()
    certified = (margin > bound + 1e-5) & (original == guards)
    correct = changed.argmax(-1) == guards
    if bool((certified & ~correct).any()):
        raise AssertionError("A certified guard changed.")
    return int(certified.sum()), int(correct.sum()), int(guards.numel())


@torch.no_grad()
def one_stream(model, net, item, engine, guest, plan, g, distortion):
    store = SnapshotStore()
    slots = item.keys.shape[-1]
    initial = item.old % DELETED
    for i, value in enumerate(initial[0].tolist()):
        store.commit(f"item-{i}", {"value": value})
    old_a, old_b = [int(initial[0, i]) for i in (0, 1)]
    events = (
        ("update", 0, 1, replacement(old_a, 1), True),
        ("stale_conflict", 0, 1, replacement(old_a, 4), False),
        ("second_key", 1, 1, replacement(old_b, 3), True),
        ("delete", 0, 2, DELETED, True),
        ("stale_revival", 0, 2, old_a, False),
        ("republish", 0, 3, replacement(old_a, 7), True),
    )
    source = model.prefill(item.keys, initial, item.chart_a)
    active = torch.zeros_like(source.recurrent)
    stats = Counter()
    for name, slot, base, incoming, authorized in events:
        previous_digest = store.head_digest
        written = set_value(store, slot, base, incoming)
        if written != authorized or (not authorized and store.head_digest != previous_digest):
            raise AssertionError("Lifecycle accepted a stale version.")
        want = current(store, slots)
        # New wording is represented by an independent disturbance to the address chart at each read.
        chart = distortion * torch.nn.functional.normalize(torch.randn(1, slots, item.chart_b.shape[-1], generator=g), dim=-1)
        fresh = model.prefill(item.keys, initial, chart)
        if authorized:
            protected_slots = [j for j in range(slots) if j != slot]
            regular = edited(source, active, list(range(slots)))
            receiver = edited(fresh, active, protected_slots)
            cert, protected, trials = certify_rank_one(model, regular, receiver, slot, want[:, slot], DOSES[0],
                                                        want[:, protected_slots])
            stats.update(certified_reads=cert, actually_preserved_reads=protected, certificate_reads=trials)
            tx = Update(model, net, item, source, fresh, active, slot, want)
            if execute(engine, guest, plan, tx):
                active = active + tx.installed
                stats["commits"] += 1
            stats["tensor_probes"] += len(tx.attempts)
        inferred = model.logits(fresh, active).argmax(-1)
        rebuilt = model.logits(model.prefill(item.keys, want, chart)).argmax(-1)
        remaining = list(range(2, slots))
        stats["steps"] += 1
        stats["fresh_joint"] += int((inferred == want).all())
        stats["rebuild_joint"] += int((rebuilt == want).all())
        stats["untouched_guard_set"] += int((inferred[:, remaining] == want[:, remaining]).all())
        stats[f"{name}_cell"] += int(inferred[0, slot] == want[0, slot])
        stats[f"{name}_joint"] += int((inferred == want).all())
    stats["stale_rejected"] = 2
    return stats


def run(args):
    torch.set_num_threads(1)
    weights = torch.load(args.hybrid, map_location="cpu", weights_only=True)
    code = json.loads(args.wasm.read_bytes())
    plan = code["plan"]
    engine = wasmtime.Engine()
    guest, digest = compile_plan(engine, plan)
    if digest != code["authoring"]["binary_sha256"]:
        raise ValueError("The authorized guest program changed.")
    rows = []
    for seed in SEEDS:
        for mode in ("recall", "local", "cross_context"):
            model = HybridMemory().eval()
            model.load_state_dict(weights[f"{seed}:{mode}"])
            net, fitting = fit_hypernetwork(model)
            for distortion in (.65, 1.25):
                g = torch.Generator().manual_seed(728591)
                start = perf_counter()
                result = Counter()
                for i in range(TRIALS):
                    item = episode(g, 10 + i % 5, distortion, batch=1)
                    result.update(one_stream(model, net, item, engine, guest, plan, g, distortion))
                rows.append({"seed": seed, "training": mode, "chart_distortion": distortion,
                             "seconds": perf_counter() - start, "trials": TRIALS, "fit": fitting,
                             "results": dict(result)})
            print(seed, mode, flush=True)
    return {"model_checkpoint_sha256": sha256(args.hybrid.read_bytes()).hexdigest(),
            "wasm_guest_sha256": digest, "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "rows": rows}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("hybrid", "wasm", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8")
