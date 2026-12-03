"""Compare complete truth-table and exact boundary audits on local model programs."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from urllib.request import Request, urlopen

from visuaml.fast_weights.boolean_rule import compile_boolean_mask, compile_logic_aliases
from visuaml.fast_weights.monotone_audit import monotone_boundary
from visuaml.fast_weights.operator_catalogue import CatalogueEntry, CatalogueIndex
from visuaml.fast_weights.rule_audit import run_audit


VARIABLES = tuple("abcdef")
FIELDS = "notebook archive dispatch ledger manifest registry".split()
WIDTH = len(VARIABLES)
ROWS = 1 << WIDTH
CASES = (
    ("two_routes", 32, lambda a, b, c, d, e, f: ((a and b) or (c and d)) and e and not f, (
        "Require a manifest match and a registry mismatch. In addition, require either both notebook and archive matches or both dispatch and ledger matches.",
        "The notebook plus archive and the dispatch plus ledger are two alternative routes. On either route the manifest must match and the registry must fail.",
    )),
    ("three_clauses", 32, lambda a, b, c, d, e, f: (a or b) and (c or d) and (e or not f), (
        "All three conditions must hold. One of notebook and archive matches. One of dispatch and ledger matches. Either the manifest matches or the registry fails.",
        "A case needs a notebook or archive match, a dispatch or ledger match, and a manifest match or a registry mismatch.",
    )),
    ("two_of_three", 32, lambda a, b, c, d, e, f: sum((a and b, c and d, e and not f)) >= 2, (
        "Qualify when at least two of these groups succeed. Group one is notebook and archive matching. Group two is dispatch and ledger matching. Group three is manifest matching and registry failing.",
        "Count successful pairs. Notebook with archive is successful if both match. Dispatch with ledger is successful if both match. Manifest with registry is successful if the first matches and the second fails. Two or more successful pairs qualify.",
    )),
    ("alternative_triples", 32, lambda a, b, c, d, e, f: (a and b and c) or (d and e and not f), (
        "Either all three of notebook, archive, and dispatch match, or ledger and manifest match and registry fails.",
        "There are two independent ways to qualify. Match notebook, archive, and dispatch. Or match ledger and manifest while registry does not match.",
    )),
    ("two_vetoes", 48, lambda a, b, c, d, e, f: (a or b or c) and d and not e and not f, (
        "The ledger must match, and at least one of notebook, archive, or dispatch must match. A match in either manifest or registry disqualifies the case.",
        "Reject any manifest or registry match. Otherwise require a matching ledger and at least one match among notebook, archive, and dispatch.",
    )),
    ("single_joint_veto", 48, lambda a, b, c, d, e, f: ((a and b) or (c and d)) and not (e and f), (
        "Qualify on matching notebook and archive, or matching dispatch and ledger. Veto the result only if both manifest and registry match.",
        "Both manifest and registry matching overrides every approval. Otherwise either a matching notebook with archive or a matching dispatch with ledger is sufficient.",
    )),
)


def cases():
    for name, negative, predicate, forms in CASES:
        expected = sum(bool(predicate(*(bool(row & 1 << i) for i in range(WIDTH)))) << row
                       for row in range(ROWS))
        for form, wording in enumerate(forms):
            task = "A parcel is being evaluated for release." if form == 0 else "A museum is evaluating a loan request."
            yield f"{name}:{form}", negative, task + " " + wording, expected


def author(url, model, prompt):
    bindings = ", ".join(f"{symbol} = {field} matches" for symbol, field in zip(VARIABLES, FIELDS, strict=True))
    instruction = (
        f"Translate the rule into a Boolean expression. Inputs: {bindings}. "
        "True means the case qualifies. Use parenthesized and, or, and not expressions with those variable letters. "
        "Return the expression field. Include every condition."
    )
    payload = {"model": model, "temperature": 0, "max_tokens": 160, "reasoning_effort": "none",
               "chat_template_kwargs": {"enable_thinking": False},
               "messages": [{"role": "system", "content": instruction}, {"role": "user", "content": prompt}],
               "response_format": {"type": "json_schema", "json_schema": {
                   "name": "rule", "strict": True, "schema": {"type": "object", "required": ["expression"],
                   "properties": {"expression": {"type": "string"}}, "additionalProperties": False}}}}
    request = Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    start = perf_counter()
    with urlopen(request, timeout=60) as response:
        packet = json.load(response)
    msg = packet["choices"][0]
    return {"text": msg["message"]["content"], "seconds": perf_counter() - start,
            "usage": packet.get("usage"), "finish_reason": msg["finish_reason"]}


def measure(candidate, expected, negative):
    start = perf_counter()
    difference = candidate ^ expected
    full_spent, full_witness = run_audit(tuple(range(ROWS)), lambda row: bool(difference & (1 << row)))
    full_seconds = perf_counter() - start
    start = perf_counter()
    try:
        boundary = monotone_boundary(candidate, WIDTH, negative)
    except ValueError:
        assert difference
        return {"correct": False, "passes_polarity": False, "full_labels": full_spent,
                "full_counterexample": full_witness, "boundary_labels": 0,
                "full_seconds": full_seconds, "boundary_seconds": perf_counter() - start}
    boundary_spent, witness = run_audit(boundary.rows, lambda row: bool(difference & (1 << row)))
    assert (witness is None) == (difference == 0)
    return {"correct": not difference, "passes_polarity": True, "full_labels": full_spent,
            "full_counterexample": full_witness, "boundary_labels": boundary_spent, "boundary_counterexample": witness,
            "full_seconds": full_seconds, "boundary_seconds": perf_counter() - start,
            "minimal_true": boundary.minimal_true, "maximal_false": boundary.maximal_false}


def run(args):
    script_hash = sha256(Path(__file__).read_bytes()).hexdigest()
    prior = {}
    replay_sha = None
    if args.replay:
        raw = args.replay.read_bytes()
        receipt = json.loads(raw)
        if receipt["model"] != args.model:
            raise ValueError("Replay model and receipt do not match.")
        prior = {row["id"]: row for row in receipt["rows"]}
        replay_sha = sha256(raw).hexdigest()
    parser = compile_logic_aliases if args.aliases else compile_boolean_mask
    details, totals = [], Counter()
    for name, negative, prompt, expected in cases():
        gold_boundary = monotone_boundary(expected, WIDTH, negative)
        # An arbitrary oracle could differ at any nonboundary input. The
        # control changes one of those answers and verifies that the polarity
        # assumption would be broken even though the boundary still agrees.
        outside = [row for row in range(ROWS) if row not in gold_boundary.rows]
        totals["target_boundary_rows"] += len(gold_boundary.rows)
        for row in outside:
            try:
                monotone_boundary(expected ^ (1 << row), WIDTH, negative)
            except ValueError:
                totals["off_class_hidden_errors"] += 1
            else:
                raise AssertionError("A hidden mutation preserved polarity.")
        if args.replay:
            original = prior[name]
            if (original["prompt"], original["expected"], original["negative"]) != (prompt, expected, negative):
                raise ValueError("Replay fixture differs from the recorded authoring prompt.")
            response = original["author"]
        else:
            response = author(args.url, args.model, prompt)
        try:
            text = json.loads(response["text"] or "{}")
            candidate = parser(text.get("expression"), VARIABLES)
        except (ValueError, AttributeError) as exc:
            row_result = {"typed": False, "error": str(exc)}
        else:
            row_result = {"typed": True, "candidate": candidate, **measure(candidate, expected, negative)}
            totals.update(typed=1, correct=int(row_result["correct"]), polarity_pass=int(row_result["passes_polarity"]),
                          full_labels=row_result["full_labels"], boundary_labels=row_result["boundary_labels"],
                          accepted_full_labels=ROWS if row_result["correct"] else 0,
                          accepted_boundary_labels=row_result["boundary_labels"] if row_result["correct"] else 0)
        totals.update(policies=1, author_seconds=response["seconds"])
        details.append({"id": name, "prompt": prompt, "negative": negative, "expected": expected,
                        "reference_boundary": gold_boundary.rows, "author": response, "result": row_result})
        print(args.model, name, row_result.get("correct"), row_result.get("full_labels"),
              row_result.get("boundary_labels"), flush=True)
    index = CatalogueIndex().extend([
        CatalogueEntry.create(f"rules.monotone_boundary.{args.model}", "motif",
                              "Exact boundary audit under signed monotonicity",
                              tags=("rule_verification", "monotonicity", "counterexample_search"),
                              evidence={"measurements": totals, "scope": "six declared Boolean input directions"})
    ])
    return {"model": args.model, "width": WIDTH, "source_sha256": script_hash, "aliases": args.aliases,
            "replay_sha256": replay_sha, "totals": totals,
            "rows": details, "motif_catalogue": index.as_dict()}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("output", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:1234/v1/chat/completions")
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--aliases", action="store_true")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8")
