"""Measure local end-to-end break-even for a generated WASM policy program."""

from argparse import ArgumentParser
from datetime import date, timedelta
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import perf_counter

import torch
from torch import nn

from evaluate_p_policy import model_request, ref_chain, resolve, score
from versioned_policy_cases import CONFIRMATION, Case, Document, suite
from wasm_policy_program import BOOSTS, WasmRanker, completion, encode, rank_reference, verify


OPEN_END = 4_000_000
DATE = date(2025, 1, 1)


def candidate_arguments(case, boost):
    asof = date.fromisoformat(case.asof).toordinal()
    for doc in case.documents:
        scope = 2 if doc.scope == case.scope else 1 if doc.scope == "all" else 0
        expiry = date.fromisoformat(doc.end).toordinal() if doc.end else OPEN_END
        yield date.fromisoformat(doc.start).toordinal(), expiry, asof, scope, int(doc.authority == "binding"), boost


def resolve_scores(case, values):
    ranked = [(value, doc) for value, doc in zip(values, case.documents, strict=True) if value >= 0]
    if not ranked:
        return {"role": "abstain", "sources": []}
    best = max(value for value, _ in ranked)
    anchors = sorted((doc for value, doc in ranked if value == best), key=lambda doc: doc.id)
    return resolve(case, anchors) or ref_chain(case, anchors)


def decision(case, rank, boost):
    return resolve_scores(case, (rank(*arguments) for arguments in candidate_arguments(case, boost)))


def compare_gap(gap, boost):
    return 1 if boost > gap else -1 if boost < gap else 0


def support(gen, mode, held=False):
    near = gen.randint(47, 59) if held else gen.randint(11, 46)
    far = gen.randint(61, 75) if held else gen.randint(76, 150)
    gaps = [near, far, gen.randint(-30, -1), gen.randint(180, 220)]
    gen.shuffle(gaps)
    return [(gap, compare_gap(gap, BOOSTS[mode])) for gap in gaps]


def represent(items):
    return [[gap / 220., float(winner)] for gap, winner in items]


class PolicyHypernetwork(nn.Module):
    """Turn past decisions into a temporary quantized scope weight."""
    def __init__(self):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(2, 16), nn.Tanh(), nn.Linear(16, 16), nn.Tanh())
        self.weight_classes = nn.Linear(16, len(BOOSTS))

    def forward(self, examples):
        return self.weight_classes(self.embed(examples).mean(dim=-2))

    @torch.inference_mode()
    def adapt(self, examples):
        logits = self(torch.tensor(represent(examples), dtype=torch.float32))
        return BOOSTS[int(logits.argmax())]


def train_hypernetwork():
    start = perf_counter()
    torch.manual_seed(66329)
    rng = Random(425290)
    model = PolicyHypernetwork()
    train = [(represent(support(rng, i % len(BOOSTS))), i % len(BOOSTS)) for i in range(768)]
    x, y = zip(*train, strict=True)
    x, y = torch.tensor(x), torch.tensor(y)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.025)
    for step in range(120):
        batch = torch.randint(len(y), (64,))
        optimizer.zero_grad(set_to_none=True)
        nn.functional.cross_entropy(model(x[batch]), y[batch]).backward()
        optimizer.step()
    return model.eval(), {"training_seconds": perf_counter() - start, "train_episodes": len(y),
                          "steps": 120, "parameters": sum(w.numel() for w in model.parameters()),
                          "seed": 66329, "support_seed": 425290}


def symbolic_adapt(examples):
    weights = [boost for boost in BOOSTS if all(compare_gap(gap, boost) == won for gap, won in examples)]
    if len(weights) != 1:
        raise ValueError("Support examples do not uniquely identify a weight.")
    return weights[0]


def challenge(rng, index, gap, boost, protected=False):
    base = DATE + timedelta(days=rng.randint(0, 200))
    asof = base + timedelta(days=max(gap, 0) + 15)
    scope = f"Team-{rng.randrange(1000, 9999)}"
    roles = rng.sample(("manager", "security", "operations", "risk", "director", "legal"), 4)
    ids = [f"D{i}" for i in rng.sample(range(100, 1000), 4)]
    docs = [
        Document(ids[0], "Global schedule", "all", str(base + timedelta(days=gap)), None, "binding", f"Approver: {roles[0]}."),
        Document(ids[1], "Team schedule", scope, str(base), str(asof) if protected else None, "binding", f"Approver: {roles[1]}."),
        Document(ids[2], "Later draft", scope, str(asof), None, "draft", f"Approver: {roles[2]}."),
        Document(ids[3], "Different team schedule", scope + "-other", str(asof), None, "binding", f"Approver: {roles[3]}."),
    ]
    winner = -1 if protected else compare_gap(gap, boost)
    role, refs = (roles[0], (ids[0],)) if winner == -1 else (roles[1], (ids[1],)) if winner == 1 else ("abstain", tuple(ids[:2]))
    rng.shuffle(docs)
    question = f"Who can approve this request for {scope} as of {asof}? Cite each controlling record."
    return Case(f"adapt-{index}", "precedence", "protected" if protected else "changed", scope,
                str(asof), "purchase approval", question, tuple(docs), role, refs)


def adaptation_request(model, case, examples):
    support_lines = "\n".join(f"- Gap {gap} days: {'team' if winner == 1 else 'global'} won."
                              for gap, winner in examples)
    prompt = f"""Resolve a policy from prior decisions and this new packet.
Only binding records for the exact team or all teams count. Effective dates are inclusive and
expiration dates exclusive. Among eligible records, score start day plus a bonus for an exact
team record. The new policy's bonus is either 0, 60, or 1000000 days. Infer it from the decisions
below, where gap means global start date minus team start date. If best scores tie with different
roles, abstain and cite both. Return role and sources.
{support_lines}

{case.question}
""" + "\n\n".join(document.render() for document in case.documents)
    schema = {"type": "object", "properties": {"role": {"type": "string",
              "enum": ["manager", "security", "operations", "risk", "director", "legal", "abstain"]},
              "sources": {"type": "array", "items": {"type": "string",
              "enum": [d.id for d in case.documents]}, "maxItems": 4}},
              "required": ["role", "sources"], "additionalProperties": False}
    receipt = completion("http://127.0.0.1:1234/v1/chat/completions", model, prompt, schema, 120)
    try:
        result = json.loads(receipt["raw"])
    except (ValueError, TypeError):
        result = None
    return result, receipt


def attempt(case, operation):
    start = perf_counter()
    result, extra = operation()
    elapsed = perf_counter() - start
    return {"seconds": elapsed, "answer": result, **score(result, case), "detail": extra}


def evaluate_rows(case, ranker, inferred, scripted, direct=None, shuffle=None):
    operations = {
        "wasm_hyper": lambda: (decision(case, ranker, inferred), None),
        "wasm_fixed": lambda: (decision(case, ranker, BOOSTS[-1]), None),
        "resolver": lambda: (decision(case, rank_reference, scripted), None),
    }
    if direct is not None:
        operations["model"] = direct
    order = list(operations)
    if shuffle is not None:
        shuffle.shuffle(order)
    return {"id": case.id, "kind": case.kind, "expected": {"role": case.answer, "sources": case.sources},
            "arms": {arm: attempt(case, operations[arm]) for arm in order}}


def break_even(rows, setup_left, setup_right, left="wasm_hyper", right="model"):
    elapsed_left, elapsed_right = setup_left, setup_right
    n_left = n_right = 0
    trace = []
    for row in rows:
        arms = row["arms"]
        a, b = arms[left], arms[right]
        elapsed_left += a["seconds"] + row.get("setup", {}).get(left, 0.)
        elapsed_right += b["seconds"] + row.get("setup", {}).get(right, 0.)
        n_left += a["joint"]
        n_right += b["joint"]
        trace.append(elapsed_left <= elapsed_right and n_left >= n_right)
    sustained = 1 + max((i + 1 for i, won in enumerate(trace) if not won), default=0)
    return {"requests": len(rows), "first": next((i + 1 for i, won in enumerate(trace) if won), None),
            "sustained": sustained if sustained <= len(rows) else None,
            "seconds": {left: elapsed_left, right: elapsed_right},
            "correct": {left: n_left, right: n_right}}


def run(args):
    torch.set_num_threads(1)
    spec = json.loads(args.program.read_bytes())
    model = spec["model"]
    start = perf_counter()
    wat = encode(spec["expression"])
    if sha256(wat.encode()).hexdigest() != spec["wat_sha256"]:
        raise ValueError("Program hash mismatch.")
    ranker = WasmRanker(wat)
    checks = verify(ranker)
    instantiate = perf_counter() - start
    hypernetwork, training = train_hypernetwork()
    model_load = json.loads(args.model_load.read_bytes())
    exploratory = sum(json.loads(path.read_bytes())["setup_seconds"] for path in args.exploratory)
    order = Random(84410)
    report = {"program_sha256": spec["wat_sha256"], "model": model, "model_load_seconds": model_load,
              "generation_setup_seconds": spec["setup_seconds"], "exploratory_generation_seconds": exploratory,
              "reload_validation_seconds": instantiate, "verification_cases": checks, "hypernetwork": training,
              "policy": [], "adaptation": []}
    for case in suite(CONFIRMATION[:args.policy_packets], True):
        direct = lambda: model_request("lmstudio", model, case, case.documents)
        report["policy"].append(evaluate_rows(case, ranker, BOOSTS[-1], BOOSTS[-1], direct, order))
        print(case.id, flush=True)

    rng = Random(12426043)
    for episode in range(60):
        mode = episode % len(BOOSTS)
        examples = support(rng, mode, held=True)
        start = perf_counter()
        inferred = hypernetwork.adapt(examples)
        inference_seconds = perf_counter() - start
        start = perf_counter()
        scripted = symbolic_adapt(examples)
        resolver_setup = perf_counter() - start
        rows = []
        for question, gap in enumerate((rng.randint(6, 59), rng.randint(61, 165), rng.randint(8, 100))):
            case = challenge(rng, f"{episode}-{question}", gap, BOOSTS[mode], protected=question == 2)
            direct = None
            if episode < args.model_episodes and question < 2:
                direct = lambda: adaptation_request(model, case, examples)
            row = evaluate_rows(case, ranker, inferred, scripted, direct, order)
            if question == 0:
                row["setup"] = {"wasm_hyper": inference_seconds, "resolver": resolver_setup}
            rows.append(row)
        report["adaptation"].append({"episode": episode, "support": examples, "expected_boost": BOOSTS[mode],
                                     "generated_boost": inferred, "rows": rows})
    predicted = [row for e in report["adaptation"] for row in e["rows"] if "model" in row["arms"]]
    for label, cases, extra_setup in (("policy", report["policy"], 0.),
                                     ("adaptation", predicted, training["training_seconds"])):
        cold_a = spec["setup_seconds"] + instantiate + extra_setup
        report[label + "_break_even"] = {
            "versus_model": break_even(cases, cold_a + model_load, model_load),
            "including_prototype_exploration": break_even(cases, cold_a + model_load + exploratory, model_load),
            "versus_resolver": break_even(cases, cold_a + model_load, 0., right="resolver"),
        }
    # Fresh processes can recreate the program from its expression receipt and the issued scalar.
    start = perf_counter()
    restored = WasmRanker(wat)
    persisted = [(episode["support"], episode["generated_boost"]) for episode in report["adaptation"]]
    restored_weights = json.loads(json.dumps(persisted))
    match = all(restored(738000, OPEN_END, 738100, 2, 1, stored) ==
                ranker(738000, OPEN_END, 738100, 2, 1, original)
                for (_, original), (_, stored) in zip(persisted, restored_weights, strict=True))
    report["fresh_instance"] = {"seconds": perf_counter() - start, "matched": match, "weights": len(persisted)}
    return report


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("program", type=Path)
    parser.add_argument("model_load", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--exploratory", type=Path, nargs="*", default=())
    parser.add_argument("--policy-packets", type=int, choices=range(1, len(CONFIRMATION) + 1),
                        default=len(CONFIRMATION))
    parser.add_argument("--model-episodes", type=int, choices=range(1, 61), default=9)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8")
