"""Compare raw model interpretation, evidence-checked repair, and an explicit resolver."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re
from time import perf_counter

import torch
import wasmtime

from bench_semantic_wasm_memory import CODES, FIELDS, REQUESTS, pipeline
from train_hybrid_editable_memory import SEEDS, HybridMemory
from wasm_tensor_memory import compile_plan, fit_hypernetwork


def cited_operation(text):
    """Resolve the small grammar where the request explicitly names all mutation fields."""
    clean = text.lower()
    fields = [i for i, field in enumerate(FIELDS) if re.search(rf"\b{field.replace('_', ' ')}\b", clean)]
    revisions = re.findall(r"\brevision\s+(\d+)\b", clean)
    codes = [i for i, code in enumerate(CODES) if re.search(rf"\b{re.escape(code)}\b", clean)]
    if len(fields) != 1 or len(revisions) > 1 or len(codes) > 1:
        raise ValueError("Ambiguous field, code, or base revision.")
    if not revisions and not codes:
        return "read", fields[0], 0, None
    if len(revisions) == 1 and int(revisions[0]) > 0:
        if codes:
            return "write", fields[0], int(revisions[0]), codes[0]
        if re.search(r"\b(retire|out of service|delete|withdraw)\b", clean):
            return "retire", fields[0], int(revisions[0]), None
    raise ValueError("Mutation lacks a complete explicit version contract.")


def run(args):
    torch.set_num_threads(1)
    raw = json.loads(args.semantic.read_bytes())
    code = json.loads(args.wasm.read_bytes())
    model = HybridMemory().eval()
    model.load_state_dict(torch.load(args.hybrid, map_location="cpu", weights_only=True)[f"{SEEDS[0]}:cross_context"])
    hyper, _ = fit_hypernetwork(model)
    engine = wasmtime.Engine()
    plan = code["plan"]
    guest, guest_digest = compile_plan(engine, plan)
    if guest_digest != raw["wasm_guest_sha256"]:
        raise ValueError("Native guest changed.")
    actions = []
    rows = []
    for authored, (text, intended, _) in zip(raw["semantic_requests"], REQUESTS, strict=True):
        if authored["request"] != text:
            raise ValueError("The semantic request fixture changed.")
        start = perf_counter()
        observed = tuple(authored["observed"])
        conventional = cited_operation(text)
        repaired = observed if observed == conventional else conventional
        rows.append({"text": text, "expected": intended, "model": observed, "explicit_resolver": conventional,
                     "model_rejected": observed != conventional, "repaired": repaired, "repair_seconds": perf_counter() - start})
        actions.append(repaired)
    g = torch.Generator().manual_seed(636491)
    actual = [row for i in range(12) for row in pipeline(model, hyper, engine, guest, plan, g, i, actions)]
    return {"guest_sha256": guest_digest, "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "requests": rows, "fresh_tensor_executions": actual,
            "replay": "same eleven utterances; explicit field constraints added after observing the original errors"}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("hybrid", "wasm", "semantic", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8")
