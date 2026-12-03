"""Interpret registry requests, then dispatch verified native tensor writes through WASM."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import torch
import wasmtime

from bench_hybrid_memory_lifecycle import DELETED, Update, current, set_value
from train_hybrid_editable_memory import SEEDS, HybridMemory, episode
from visuaml.fast_weights.version_index import SnapshotStore
from wasm_policy_program import completion
from wasm_tensor_memory import compile_plan, execute, fit_hypernetwork


FIELDS = ("valve_log", "coolant_note", "pressure_card")
CODES = ("red pin", "blue cap", "amber link", "green seal", "brass hook", "iron clip", "clay bead", "wax ring",
         "white wire", "gray screw", "silver bolt", "black key", "ivory tag", "lime band", "copper latch")
SCHEMA = {"type": "object", "properties": {
    "intent": {"type": "string", "enum": ["write", "retire", "read"]},
    "record": {"type": "string", "enum": list(FIELDS)},
    "base_revision": {"type": "integer", "minimum": 0, "maximum": 4},
    "code": {"type": "string", "enum": ["", *CODES]},
}, "required": ["intent", "record", "base_revision", "code"], "additionalProperties": False}
PROMPT = """Interpret a technician's registry request into JSON.
The three record names are valve_log, coolant_note, pressure_card, sometimes written with spaces.
Use write to change or restore a code, retire to delete its current code, and read to look it up.
For write or retire, base_revision is the stated existing version that must still be current.
Use base_revision 0 for an ordinary read. Only a write supplies a code; otherwise code is "".
This step reports the request. A separate version check decides whether the request can execute.
"""
REQUESTS = (
    ("Move the valve log to lime band, provided the current copy is revision 1.", ("write", 0, 1, 13), True),
    ("For valve log I want copper latch. I'm still working from revision 1.", ("write", 0, 1, 14), False),
    ("Check which code the pressure card currently lists.", ("read", 2, 0, None), None),
    ("Please replace the coolant note's revision 1 code with red pin.", ("write", 1, 1, 0), True),
    ("Take the valve log out of service if revision 2 is still current.", ("retire", 0, 2, None), True),
    ("For the valve log, what code should staff use now?", ("read", 0, 0, None), None),
    ("Bring back blue cap for the valve log; this request was based on revision 2.", ("write", 0, 2, 1), False),
    ("Read the coolant note.", ("read", 1, 0, None), None),
    ("Put the valve log back in service with ivory tag, against revision 3.", ("write", 0, 3, 12), True),
    ("What is the current valve log code after the change?", ("read", 0, 0, None), None),
    ("Look up the pressure card again.", ("read", 2, 0, None), None),
)


def parsed(raw):
    p = json.loads(raw)
    return p["intent"], FIELDS.index(p["record"]), p["base_revision"], CODES.index(p["code"]) if p["code"] else None


@torch.no_grad()
def pipeline(model, hyper, engine, guest, plan, g, episode_id, interpretations):
    item = episode(g, 10, .7, batch=1)
    old = item.old % DELETED
    store = SnapshotStore()
    expected_store = SnapshotStore()
    for slot, value in enumerate(old[0].tolist()):
        store.commit(f"item-{slot}", {"value": value})
        expected_store.commit(f"item-{slot}", {"value": value})
    source = model.prefill(item.keys, old, item.chart_a)
    delta = torch.zeros_like(source.recurrent)
    results = []
    for i, (_, expected, expected_write) in enumerate(REQUESTS):
        intent, slot, rev, code = interpretations[i]
        expected_intent, expected_slot, expected_rev, expected_code = expected
        if expected_intent != "read":
            assert set_value(expected_store, expected_slot, expected_rev,
                             DELETED if expected_intent == "retire" else expected_code) == expected_write
        start = perf_counter()
        native_write = None
        authorized = None
        chart = .85 * torch.nn.functional.normalize(torch.randn(item.chart_b.shape, generator=g), dim=-1)
        fresh = model.prefill(item.keys, old, chart)
        if intent != "read":
            authoritative = DELETED if intent == "retire" else code
            authorized = authoritative is not None and set_value(store, slot, rev, authoritative)
            if authorized:
                intended = current(store, item.keys.shape[-1])
                tx = Update(model, hyper, item, source, fresh, delta, slot, intended)
                native_write = bool(execute(engine, guest, plan, tx))
                if native_write:
                    delta = delta + tx.installed
        want = current(expected_store, item.keys.shape[-1])
        output = model.logits(fresh, delta).argmax(-1)
        rebuilt = model.logits(model.prefill(item.keys, want, chart)).argmax(-1)
        results.append({"episode": episode_id, "request": i, "interpreted_exact": interpretations[i] == expected,
                        "authorized": authorized, "authorization_exact": authorized == expected_write,
                        "native_write": native_write, "cell_exact": int(output[0, expected_slot]) == int(want[0, expected_slot]),
                        "all_exact": bool((output == want).all()), "rebuilt_exact": bool((rebuilt == want).all()),
                        "outside_these_records_exact": bool((output[:, 3:] == want[:, 3:]).all()),
                        "seconds": perf_counter() - start})
    return results


def run(args):
    torch.set_num_threads(1)
    model = HybridMemory().eval()
    model.load_state_dict(torch.load(args.hybrid, weights_only=True, map_location="cpu")[f"{SEEDS[0]}:cross_context"])
    hyper, calibration = fit_hypernetwork(model)
    authored = json.loads(args.wasm.read_bytes())
    engine = wasmtime.Engine()
    plan = authored["plan"]
    guest, digest = compile_plan(engine, plan)
    if digest != authored["authoring"]["binary_sha256"]:
        raise ValueError("The previously authorized WASM program changed.")
    outputs = []
    results = []
    g = torch.Generator().manual_seed(636491)
    for i, (text, expected, _) in enumerate(REQUESTS):
        reply = completion(args.url, args.model, PROMPT + f"\nRequest: {text}", SCHEMA, 140)
        result = parsed(reply["raw"])
        outputs.append(result)
        results.append({"request": text, "expected": expected, "observed": result,
                        "exact": result == expected, "model_call": reply})
        print(i, result == expected, flush=True)
    native = [row for i in range(12) for row in pipeline(model, hyper, engine, guest, plan, g, i, outputs)]
    return {"model": args.model, "wasm_guest_sha256": digest, "calibration": calibration,
            "semantic_requests": results, "fresh_tensor_executions": native,
            "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("hybrid", "wasm", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--url", default="http://127.0.0.1:1234/v1/chat/completions")
    p.add_argument("--model", default="visuaml-x7")
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8")
