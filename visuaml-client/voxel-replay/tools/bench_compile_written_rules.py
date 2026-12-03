"""Compile written policies once, then replay them over changing record versions."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
from time import perf_counter
from urllib.request import Request, urlopen

from bench_language_rule_controls import CODEBOOK, ask
from visuaml.fast_weights.boolean_rule import BooleanRule, FIELDS
from visuaml.fast_weights.operator_catalogue import CatalogueEntry, CatalogueIndex
from visuaml.fast_weights.version_index import SnapshotStore


RULES = (
    ("and_over_or", lambda n, a, d: n and (a or d), (
        "Require a matching notebook code and at least one matching code from the archive and dispatch records.",
        "Either the archive or dispatch can supply the extra match, but the notebook must match in every case.",
    )),
    ("or_over_and", lambda n, a, d: (n and a) or d, (
        "A matching dispatch code is sufficient on its own. Otherwise, both the notebook and archive must match.",
        "A notebook match counts only with an archive match. A dispatch match is a separate way to qualify.",
    )),
    ("veto", lambda n, a, d: (n or a) and not d, (
        "Qualify if the notebook or archive matches, except that a matching dispatch code vetoes the result.",
        "Reject any dispatch match. Among the remaining cases, either a notebook or archive match is enough.",
    )),
    ("exactly_one", lambda n, a, d: sum((n, a, d)) == 1, (
        "Qualify when exactly one record matches. Zero, two, or three matching records do not qualify.",
        "A sole match qualifies regardless of its record. A second match disqualifies the request.",
    )),
)
DOMAINS = (("shipping", "release the parcel", "hold the parcel"),
           ("filing", "file today", "file tomorrow"))
SCHEMA = {
    "type": "object",
    "properties": {**{field: {"type": "string"} for field in FIELDS},
                   "expression": {"type": "string"}, "positive_label": {"type": "string", "enum": ["A", "B"]}},
    "required": [*FIELDS, "expression", "positive_label"],
    "additionalProperties": False,
}
AUDITS = {"one_row": (7,), "four_rows": (0, 1, 2, 4), "exhaustive": tuple(range(8))}


def instances():
    generator = random.Random(197631)
    for domain, yes, no in DOMAINS:
        for name, predicate, forms in RULES:
            for variant, condition in enumerate(forms):
                literals = tuple(generator.sample(CODEBOOK, 3))
                nonmatches = generator.sample(sorted(set(CODEBOOK) - set(literals)), 6)
                label = "A" if (variant == (domain == "shipping")) else "B"
                positive = yes if label == "A" else no
                negative = no if label == "A" else yes
                prompt = (f"The required notebook code is {literals[0]}, the archive code is {literals[1]}, "
                          f"and the dispatch code is {literals[2]}. {condition} "
                          f"If the request qualifies, {yes}. Otherwise, {no}. "
                          f"Choose A to {positive} or B to {negative}.")
                order = generator.sample(range(8), 8)
                yield (f"{domain}:{name}:{variant}", prompt, predicate, literals,
                       tuple(nonmatches[:3]), tuple(nonmatches[3:]), label, order)


def llm_compile(url, model, prompt, notation, include_example):
    syntax = {
        "postfix": ("Return expression as space-separated postfix: binary and, or, xor, unary not, "
                    "or ternary one (exactly one true of three)."),
        "infix": ("Return a parenthesized Boolean expression using and, or, not and ^ for XOR, "
                  "or exactly_one(n, a, d) for a sole match."),
    }
    examples = {"postfix": "Example: a d xor n and means (a XOR d) AND n. ",
                "infix": "Example: (a ^ d) and n. "}
    instructions = (
        "Translate the policy into JSON. Copy the three literal code strings exactly. "
        "Each operand compares a current record with its literal code. "
        "Use n for notebook match, a for archive match and d for dispatch match. "
        f"{syntax[notation]} "
        f"{examples[notation] if include_example else ''}"
        "The positive_label is the answer letter when the rule qualifies. Do not execute the rule."
    )
    payload = {"model": model, "temperature": 0, "max_tokens": 128, "reasoning_effort": "none",
               "chat_template_kwargs": {"enable_thinking": False},
               "messages": [{"role": "system", "content": instructions}, {"role": "user", "content": prompt}],
               "response_format": {"type": "json_schema",
                                   "json_schema": {"name": "rule", "strict": True, "schema": SCHEMA}}}
    request = Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    start = perf_counter()
    with urlopen(request, timeout=60) as response:
        packet = json.load(response)
    choice = packet["choices"][0]
    return {"text": choice["message"]["content"], "seconds": perf_counter() - start,
            "finish_reason": choice["finish_reason"], "usage": packet.get("usage")}


def values_at(literals, wrong, row):
    return {field: (literals[i] if row & (1 << i) else wrong[i]) for i, field in enumerate(FIELDS)}


def decision(predicate, row, label):
    result = predicate(*(bool(row & (1 << i)) for i in range(len(FIELDS))))
    return label if result else ("B" if label == "A" else "A")


def advances(store, row_values):
    for key, value in row_values.items():
        active = store.at(key, store.tick)
        if active is None or active.payload["code"] != value:
            store.commit(key, {"code": value})
    return store.tick


def read_records(store, tick):
    return {key: store.at(key, tick).payload["code"] for key in FIELDS}


def audit(program, literals, wrong, predicate, label):
    # Gold literals come from the independent fixture. The queried labels are
    # explicit audit costs, never evidence sent to the authoring model.
    if program is None or program.codes != literals:
        return {name: {"passed": False, "labels": 0} for name in AUDITS}
    result = {}
    for name, valuations in AUDITS.items():
        for count, row in enumerate(valuations, start=1):
            if program.decide(values_at(literals, wrong, row)) != decision(predicate, row, label):
                result[name] = {"passed": False, "labels": count}
                break
        else:
            result[name] = {"passed": True, "labels": count}
    return result


def sustained_crossover(author_time, reads):
    compiled_time, direct_time = author_time, 0.
    compiled_correct, direct_correct = 0, 0
    passes = []
    for read in reads:
        compiled_time += read["compiled_seconds"]
        direct_time += read["direct"]["seconds"]
        compiled_correct += read["compiled_exact"]
        direct_correct += read["direct_exact"]
        passes.append(compiled_time <= direct_time and compiled_correct >= direct_correct)
    last_bad = max((i for i, done in enumerate(passes) if not done), default=-1)
    return last_bad + 2 if last_bad + 1 < len(reads) else None


def run(args):
    source_sha = sha256(Path(__file__).read_bytes()).hexdigest()
    rows, totals = [], Counter()
    baseline = {}
    baseline_sha = None
    if args.baseline:
        raw_baseline = args.baseline.read_bytes()
        prior = json.loads(raw_baseline)
        if prior["model"] != args.model:
            raise ValueError("The shared direct baseline must come from the same loaded model.")
        baseline = {r["rule"]: r for r in prior["rows"]}
        baseline_sha = sha256(raw_baseline).hexdigest()
    for name, prompt, predicate, literals, audit_nonmatches, replay_nonmatches, label, order in instances():
        compiled = llm_compile(args.url, args.model, prompt, args.notation, not args.omit_example)
        start = perf_counter()
        try:
            program = BooleanRule.compile(json.loads(compiled["text"] or ""), notation=args.notation)
            error = None
        except (ValueError, TypeError) as exc:
            program, error = None, str(exc)
        audits = audit(program, literals, audit_nonmatches, predicate, label)
        compiled.update(error=error, audits=audits, check_seconds=perf_counter() - start)
        totals["programs"] += 1
        totals["well_typed"] += int(program is not None)
        totals["literals_exact"] += int(program is not None and program.codes == literals)
        store = SnapshotStore()
        reads = []
        for i, row in enumerate(order):
            tick = advances(store, values_at(literals, replay_nonmatches, row))
            start = perf_counter()
            current = read_records(store, tick)
            response = program.decide(current) if program is not None else None
            compiled_seconds = perf_counter() - start
            records = "\n".join(f"Current {key} code: {current[key]}." for key in FIELDS)
            expected = decision(predicate, row, label)
            if args.baseline:
                prior_rule = baseline[name]
                prior_read = prior_rule["reads"][i]
                if prior_rule["prompt"] != prompt or (prior_read["valuation"], prior_read["expected"]) != (row, expected):
                    raise ValueError("Direct baseline does not match the current rule and replay order.")
                direct = prior_read["direct"]
            else:
                direct = ask(args.url, args.model, "Use only the current records. Write A or B in the decision field.",
                             records + "\n\n" + prompt, "schema", True)
            reads.append({"valuation": row, "tick": tick, "expected": expected, "compiled": response,
                          "compiled_seconds": compiled_seconds, "compiled_exact": response == expected,
                          "direct": direct, "direct_exact": direct["choice"] == expected})
        correct = sum(r["compiled_exact"] for r in reads)
        direct_correct = sum(r["direct_exact"] for r in reads)
        for method, witness in audits.items():
            totals[f"{method}_labels"] += witness["labels"]
            totals[f"{method}_admitted"] += int(witness["passed"])
            totals[f"{method}_wrong_on_admission"] += int(witness["passed"] and correct < len(order))
            totals[f"{method}_hybrid_exact"] += correct if witness["passed"] else direct_correct
            downstream = sum(r["compiled_seconds"] if witness["passed"] else r["direct"]["seconds"]
                             for r in reads)
            totals[f"{method}_hybrid_seconds"] += compiled["seconds"] + compiled["check_seconds"] + downstream
        # Independent historical reads after the latest updates exercise the
        # snapshot boundary as well as compiled rule execution.
        for read in reads:
            recovered = read_records(store, read["tick"])
            assert recovered == values_at(literals, replay_nonmatches, read["valuation"])
            if program is not None:
                assert program.decide(recovered) == read["compiled"]
            totals["historical_replays"] += 1
        totals["compiled_exact"] += correct
        totals["direct_exact"] += direct_correct
        totals["direct_unparseable"] += sum(r["direct"]["choice"] is None for r in reads)
        totals["requests"] += len(reads)
        totals["author_seconds"] += compiled["seconds"] + compiled["check_seconds"]
        totals["direct_seconds"] += sum(r["direct"]["seconds"] for r in reads)
        totals["compiled_read_seconds"] += sum(r["compiled_seconds"] for r in reads)
        crossover = sustained_crossover(compiled["seconds"] + compiled["check_seconds"], reads)
        totals["raw_crossover"] += int(crossover is not None)
        totals["audited_crossover"] += int(audits["exhaustive"]["passed"] and crossover is not None)
        rows.append({"rule": name, "prompt": prompt, "compile": compiled, "reads": reads, "crossover": crossover})
        print(args.model, name, correct, direct_correct, crossover, flush=True)
    index = CatalogueIndex().extend([
        CatalogueEntry.create(f"rules.language_compile.{args.model}", "motif",
                              "Compiled Boolean policy reuse across record versions",
                              tags=("versioned_rules", "program_synthesis", "counterfactual_audit"),
                              evidence={"measurements": totals, "scope": "three comparisons, eight valuations"})
    ])
    return {"model": args.model, "notation": args.notation, "include_example": not args.omit_example,
            "shared_baseline_sha256": baseline_sha,
            "source_sha256": source_sha,
            "totals": totals, "rows": rows, "motif_catalogue": index.as_dict()}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("output", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:1234/v1/chat/completions")
    parser.add_argument("--notation", choices=("postfix", "infix"), default="postfix")
    parser.add_argument("--omit-example", action="store_true")
    parser.add_argument("--baseline", type=Path, help="Reuse measured direct calls for identical prompts and worlds.")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8")
