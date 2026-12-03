"""Run model-written, bounded tensor edit plans in a typed WASM host."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from torch import nn
import wasmtime

from train_hybrid_editable_memory import DOSES, SEEDS, HybridMemory, desired_labels, episode
from wasm_policy_program import completion


OPS = {"try_small": 0, "try_medium": 1, "try_large": 2, "try_predicted": 3}
REQUIRED = frozenset(("try_small", "try_medium", "try_large"))
SCHEMA = {"type": "object", "properties": {"probes": {
    "type": "array", "minItems": 3, "maxItems": 4, "items": {"type": "string", "enum": list(OPS)},
}}, "required": ["probes"], "additionalProperties": False}
PROMPT = """Write a program for a typed memory-edit runtime. You control the ordered probes.
Each probe creates a private bounded rank-one tensor edit, checks the requested update and old
answers in two contexts, and commits only on exact verification. Execution stops after the first
success. try_small, try_medium, try_large test norm caps 0.35, 0.65, 1.0. Include all three exactly
once. try_predicted optionally calls a hypernetwork which predicts which of those caps to try.
The runtime skips a repeated dose and allows at most three actual tensor edits. Find an order
that is likely to reduce verification work on recurring requests. Return a JSON probes array."""
HAND = ("try_small", "try_medium", "try_large")
LEARNED_HAND = ("try_predicted", *HAND)
PAIRED = 16


def compile_plan(engine, plan):
    if (not isinstance(plan, (tuple, list)) or any(not isinstance(s, str) or s not in OPS for s in plan)
            or len(set(plan)) != len(plan) or not REQUIRED.issubset(plan)):
        raise ValueError("A plan must contain the three named bounded probes, each at most once.")
    body = []
    for name in plan:
        argument = "(call $hyper)" if name == "try_predicted" else f"(i32.const {OPS[name]})"
        body.append(f"(if (call $stage {argument}) (then (return (call $commit))))")
    wat = """(module
      (import "memory" "predict_dose" (func $hyper (result i32)))
      (import "memory" "stage_and_verify" (func $stage (param i32) (result i32)))
      (import "memory" "commit" (func $commit (result i32)))
      (func (export "run") (result i32)
    """ + "\n".join(body) + "\n(i32.const 0)))"
    binary = bytes(wasmtime.wat2wasm(wat))
    return wasmtime.Module(engine, binary), sha256(binary).hexdigest()


def authorize(url, model, engine, context=""):
    start = perf_counter()
    attempts = []
    feedback = ""
    for _ in range(3):
        reply = completion(url, model, PROMPT + context + feedback, SCHEMA, 140)
        attempts.append(reply)
        try:
            plan = json.loads(reply["raw"])["probes"]
            module, digest = compile_plan(engine, plan)
        except (ValueError, KeyError, TypeError) as exc:
            reply["error"] = str(exc)
            feedback = f"\nYour prior program was rejected: {exc}. Submit a corrected array."
            continue
        return plan, module, {"attempts": attempts, "seconds": perf_counter() - start, "binary_sha256": digest}
    return None, None, {"attempts": attempts, "seconds": perf_counter() - start}


@torch.no_grad()
def inputs(model, item):
    return (model.prefill(item.keys, item.old, item.chart_a),
            model.prefill(item.keys, item.old, item.chart_b))


@torch.no_grad()
def descriptor(model, a, b, item, writes):
    clean_a, clean_b = model.logits(a), model.logits(b)
    first = item.replacements[:, :writes].unsqueeze(-1)
    desire = clean_a[:, :writes].gather(-1, first).mean(dim=(1, 2))
    old = clean_a[:, :writes].amax(dim=-1).mean(dim=-1)
    read_difference = (clean_a - clean_b).abs().mean(dim=(1, 2))
    align = (a.address * b.address).sum(-1)
    return torch.stack((desire - old, align[:, :writes].mean(-1), align.mean(-1),
                        clean_b.amax(-1).mean(-1), read_difference,
                        torch.full_like(old, writes / 4), torch.full_like(old, item.keys.shape[-1] / 16)), dim=-1)


@torch.no_grad()
def verified(model, a, b, want, offset):
    return ((model.logits(a, offset).argmax(-1) == want) &
            (model.logits(b, offset).argmax(-1) == want)).all(-1)


class DoseHypernetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(7, 24), nn.Tanh(), nn.Linear(24, len(DOSES) + 1))
        self.register_buffer("mean", torch.zeros(7))
        self.register_buffer("scale", torch.ones(7))

    def forward(self, x):
        return self.net((x - self.mean) / self.scale)

    @torch.no_grad()
    def predict(self, x):
        prediction = int(self(x).argmax(-1).item())
        return prediction if prediction < len(DOSES) else -1


def fit_hypernetwork(model):
    g = torch.Generator().manual_seed(983741)
    data_x, data_y = [], []
    start = perf_counter()
    with torch.no_grad():
        for i in range(40):
            writes = i % 3 + 1
            item = episode(g, 8 + i % 5, .6 + .13 * (i % 4))
            a, b = inputs(model, item)
            want = desired_labels(item, writes)
            candidates = [verified(model, a, b, want, model.edit(a, item.replacements, writes, d)) for d in DOSES]
            classes = torch.stack(candidates + [torch.ones_like(candidates[0])], dim=-1).long().argmax(-1)
            data_x.append(descriptor(model, a, b, item, writes))
            data_y.append(classes)
    x, y = torch.cat(data_x), torch.cat(data_y)
    label_seconds = perf_counter() - start
    torch.manual_seed(6173)
    net = DoseHypernetwork()
    net.mean.copy_(x.mean(0))
    net.scale.copy_(x.std(0).clamp_min(.01))
    optimizer = torch.optim.AdamW(net.parameters(), lr=.012)
    start = perf_counter()
    for _ in range(140):
        batch = torch.randint(len(x), (96,), generator=g)
        optimizer.zero_grad(set_to_none=True)
        nn.functional.cross_entropy(net(x[batch]), y[batch]).backward()
        optimizer.step()
    return net.eval(), {"samples": len(y), "class_counts": torch.bincount(y, minlength=4).tolist(),
                       "label_seconds": label_seconds, "fit_seconds": perf_counter() - start}


class Transaction:
    """One permission-scoped candidate cache, with a fixed shape and write budget."""
    def __init__(self, model, net, item, writes):
        self.model, self.net, self.item, self.writes = model, net, item, writes
        self.a, self.b = inputs(model, item)
        self.want = desired_labels(item, writes)
        self.attempts = []
        self.seen = set()
        self.candidate = None
        self.installed = None
        self.hyper_call = None

    def hyper(self):
        if self.hyper_call is None:
            self.hyper_call = self.net.predict(descriptor(self.model, self.a, self.b, self.item, self.writes))
        return self.hyper_call

    @torch.no_grad()
    def stage(self, index):
        self.candidate = None
        # -1 is the deliberate hypernetwork abstention; other invalid indices are protocol errors.
        if index == -1 or index in self.seen:
            return 0
        if index not in range(len(DOSES)) or self.installed is not None:
            raise ValueError("Tensor effect exceeds its declared transaction.")
        self.seen.add(index)
        dose = DOSES[index]
        offset = self.model.edit(self.a, self.item.replacements, self.writes, dose)
        if (offset.shape != self.a.recurrent.shape or offset.dtype != self.a.recurrent.dtype
                or not bool(torch.isfinite(offset).all()) or float(offset.norm()) > self.writes * dose + 1e-5):
            raise ValueError("Invalid recurrent edit shape, numeric type, or dose.")
        accepted = bool(verified(self.model, self.a, self.b, self.want, offset).item())
        self.attempts.append({"dose": dose, "verified": accepted})
        if accepted:
            self.candidate = offset
        return int(accepted)

    def commit(self):
        if self.candidate is None or self.installed is not None:
            raise ValueError("A cache write needs one current verified candidate.")
        self.installed = self.candidate
        self.candidate = None
        return 1


def execute(engine, module, plan, tx):
    if module is None:
        for op in plan:
            dose = tx.hyper() if op == "try_predicted" else OPS[op]
            if tx.stage(dose):
                return tx.commit()
        return 0
    store = wasmtime.Store(engine)
    imports = [
        wasmtime.Func(store, wasmtime.FuncType([], [wasmtime.ValType.i32()]), tx.hyper),
        wasmtime.Func(store, wasmtime.FuncType([wasmtime.ValType.i32()], [wasmtime.ValType.i32()]), tx.stage),
        wasmtime.Func(store, wasmtime.FuncType([], [wasmtime.ValType.i32()]), tx.commit),
    ]
    program = wasmtime.Instance(store, module, imports).exports(store)["run"]
    return program(store)


@torch.no_grad()
def measure(model, net, item, writes, engine, plan, compiled=None):
    start = perf_counter()
    tx = Transaction(model, net, item, writes)
    accepted = execute(engine, compiled, plan, tx)
    assert bool(accepted) == (tx.installed is not None)
    return {"seconds": perf_counter() - start, "joint": bool(accepted), "attempts": tx.attempts,
            "hyper_prediction": tx.hyper_call}


def run(args):
    torch.set_num_threads(1)
    model = HybridMemory().eval()
    digest = sha256(args.hybrid.read_bytes()).hexdigest()
    model.load_state_dict(torch.load(args.hybrid, map_location="cpu", weights_only=True)[f"{SEEDS[0]}:cross_context"])
    hyper, training = fit_hypernetwork(model)
    engine = wasmtime.Engine()
    plan, module, authoring = authorize(args.url, args.model, engine)
    if module is None:
        return {"authoring": authoring, "accepted": False}
    g = torch.Generator().manual_seed(434720)
    rows = []
    for index in range(96):
        writes = 1 + index % 3
        item = episode(g, 10 + index % 5, .8 + .18 * (index % 3), batch=1)
        entry = {"request": index, "writes": writes, "slots": item.keys.shape[-1], "arms": {}}
        arm_order = (
            ("ladder", HAND, None), ("hand_hypernetwork", LEARNED_HAND, None),
            ("wasm_once", plan, module),
        )
        offset = index % len(arm_order)
        for name, p, m in arm_order[offset:] + arm_order[:offset]:
            entry["arms"][name] = measure(model, hyper, item, writes, engine, p, m)
        assert len({arm["joint"] for arm in entry["arms"].values()}) == 1
        if index < PAIRED:
            request = f"\nThis request has {entry['slots']} records and {writes} updates."
            p, m, record = authorize(args.url, args.model, engine, request)
            result = measure(model, hyper, item, writes, engine, p, m) if m else {"joint": False, "seconds": 0.}
            result["authoring"] = record
            result["total_seconds"] = result["seconds"] + record["seconds"]
            entry["arms"]["repeated_authoring"] = result
            print(index, bool(m), result["joint"], flush=True)
        # The dictionary operates on exact keys and values, outside the tensor memory.
        started = perf_counter()
        key_ids, old_values, replacements = (x[0].tolist() for x in (item.keys, item.old, item.replacements))
        oracle = dict(zip(key_ids, old_values, strict=True))
        oracle.update(zip(key_ids[:writes], replacements[:writes], strict=True))
        wanted = desired_labels(item, writes)[0].tolist()
        entry["arms"]["dictionary"] = {"joint": [oracle[k] for k in key_ids] == wanted,
                                        "seconds": perf_counter() - started}
        rows.append(entry)
    times = {arm: median(row["arms"][arm]["seconds"] for row in rows)
             for arm in ("ladder", "hand_hypernetwork", "wasm_once", "dictionary")}
    setup = authoring["seconds"] + training["label_seconds"] + training["fit_seconds"]
    spent_once, spent_repeated, ok_once, ok_repeated = setup, training["label_seconds"] + training["fit_seconds"], 0, 0
    crossing = None
    for i, row in enumerate(rows[:PAIRED], 1):
        once, repeated = row["arms"]["wasm_once"], row["arms"]["repeated_authoring"]
        spent_once += once["seconds"]
        spent_repeated += repeated["total_seconds"]
        ok_once += once["joint"]
        ok_repeated += repeated["joint"]
        if crossing is None and spent_once <= spent_repeated and ok_once >= ok_repeated:
            crossing = i
    return {"accepted": True, "plan": plan, "hybrid_checkpoint_sha256": digest, "model": args.model,
            "authoring": authoring, "hypernetwork": training, "rows": rows, "median_online_seconds": times,
            "paired": {"queries": PAIRED, "first_break_even": crossing,
                       "once_seconds": spent_once, "repeated_seconds": spent_repeated,
                       "once_joint": ok_once, "repeated_joint": ok_repeated}}


def compare_calibrated_default(args):
    """Check whether the learned selector improves on the modal calibration dose."""
    torch.set_num_threads(1)
    model = HybridMemory().eval()
    model.load_state_dict(torch.load(args.hybrid, map_location="cpu", weights_only=True)[f"{SEEDS[0]}:cross_context"])
    net, calibration = fit_hypernetwork(model)
    modes = calibration["class_counts"][:len(DOSES)]
    winner = max(range(len(modes)), key=modes.__getitem__)
    first = HAND[winner]
    default = (first, *(i for i in HAND if i != first))
    engine = wasmtime.Engine()
    prior = json.loads(args.compare_calibrated_default.read_bytes())
    module, digest = compile_plan(engine, prior["plan"])
    if digest != prior["authoring"]["binary_sha256"]:
        raise ValueError("Saved WASM plan changed.")
    g = torch.Generator().manual_seed(434720)
    rows = []
    for index, old in enumerate(prior["rows"]):
        item = episode(g, 10 + index % 5, .8 + .18 * (index % 3), batch=1)
        writes = 1 + index % 3
        orders = [("static_modal", default, None), ("adaptive_hand", LEARNED_HAND, None),
                  ("generated_wasm", prior["plan"], module)]
        offset = index % 3
        arms = {name: measure(model, net, item, writes, engine, plan, guest) for name, plan, guest in
                orders[offset:] + orders[:offset]}
        assert all(a["joint"] == old["arms"]["ladder"]["joint"] for a in arms.values())
        rows.append(arms)
    return {"calibration": calibration, "static_modal_order": default, "rows": rows}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("hybrid", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:1234/v1/chat/completions")
    parser.add_argument("--model", default="visuaml-x7")
    parser.add_argument("--compare-calibrated-default", type=Path)
    args = parser.parse_args()
    result = compare_calibrated_default(args) if args.compare_calibrated_default else run(args)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
