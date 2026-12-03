"""Evaluate local instructed models on the same kind of rule with versioned evidence."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import random
import re
from time import perf_counter
from urllib.request import Request, urlopen

from bench_native_rule_language import KEYS, cases, resolve
from visuaml.fast_weights.version_index import SnapshotStore


CODEBOOK = ("copper bell", "amber vase", "paper crane", "wooden wheel", "silver spoon",
            "velvet cap", "glass bead", "stone cup", "linen bag", "brass key",
            "sand dollar", "satin glove")
DOCUMENT_MODES = ("full_log", "latest_only", "stale_only")


def balanced_cases(old, active):
    for item in cases(old, active):
        # Alternate the option polarity within the mixed-condition examples.
        # Across each world, old and current answers each have four A and four B.
        if (item.checks[0] == active["notebook"]) != (item.checks[1] == active["archive"]):
            if item.checks[0] != active["notebook"]:
                yield item
                continue
            other = {"A": "B", "B": "A"}
            prompt = re.sub(r"\b([AB])(?= for (?:release|hold|today|tomorrow))",
                            lambda m: other[m[1]], item.prompt)
            yield replace(item, prompt=prompt, expected=other[item.expected],
                          old_expected=other[item.old_expected], positive_label=other[item.positive_label])
        else:
            yield item


def corpus(worlds=8):
    randomizer = random.Random(417300)
    for i in range(worlds):
        values = randomizer.sample(CODEBOOK, 6)
        old, current = (dict(zip(KEYS, values[j:j + 2], strict=True)) for j in (0, 2))
        store = SnapshotStore()
        old_versions = [store.commit(key, {"code": old[key]}) for key in KEYS]
        versions = [store.commit(key, {"code": current[key]}) for key in KEYS]
        active = [store.at(k, store.tick) for k in KEYS]
        assert [v.key for v in active] == [v.key for v in versions]
        packets = [f"{v.scope.title()}, approved revision {v.revision}: {v.payload['code']}."
                   for v in [*old_versions, *active]]
        full = packets + [f"{key.title()}, proposed revision 3, pending approval: {value}."
                          for key, value in zip(KEYS, values[4:], strict=True)]
        randomizer.shuffle(full)
        yield i, old, current, {
            "full_log": full,
            "latest_only": packets[2:],
            "stale_only": packets[:2],
        }


def ask(url, model, system, text, answer_format, reasoning_off):
    payload = {"model": model, "messages": [{"role": "system", "content": system},
                                            {"role": "user", "content": text}],
               "temperature": 0, "max_tokens": 24 if answer_format == "schema" else 8}
    if reasoning_off:
        payload.update(reasoning_effort="none", chat_template_kwargs={"enable_thinking": False})
    if answer_format == "schema":
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "decision",
                "strict": True,
                "schema": {"type": "object", "properties": {"decision": {"type": "string", "enum": ["A", "B"]}},
                           "required": ["decision"], "additionalProperties": False},
            },
        }
    req = Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    start = perf_counter()
    with urlopen(req, timeout=60) as response:
        result = json.load(response)
    elapsed = perf_counter() - start
    choice = result["choices"][0]
    answer = (choice["message"]["content"] or "").strip()
    label = answer
    if answer_format == "schema":
        try:
            parsed = json.loads(answer)
        except json.JSONDecodeError:
            parsed = None
        label = parsed["decision"] if isinstance(parsed, dict) and parsed.keys() == {"decision"} else None
    return {"response": answer, "choice": label if label in ("A", "B") else None,
            "seconds": elapsed, "usage": result.get("usage"), "reported_model": result.get("model"),
            "finish_reason": choice.get("finish_reason")}


def run(args):
    instruction = ("Use the highest approved revision for each field. Ignore pending revisions. "
                   "Use the request's decision rule and answer with exactly A or B.")
    if args.answer_format == "schema":
        instruction = instruction.replace("answer with exactly A or B.", "put A or B in the decision field.")
    totals = {arm: Counter() for arm in (*DOCUMENT_MODES, "exact_resolver")}
    rows = []
    for case_id, old, active, records in corpus(args.worlds):
        decisions = list(balanced_cases(old, active))
        assert Counter(item.expected for item in decisions) == {"A": 4, "B": 4}
        assert Counter(item.old_expected for item in decisions) == {"A": 4, "B": 4}
        for decision in decisions:
            exact = resolve(decision, *(active[key] for key in KEYS))
            assert exact == decision.expected
            totals["exact_resolver"].update(calls=1, exact=1)
            answers = {}
            for arm, lines in records.items():
                prompt = "\n".join([*lines, "", decision.prompt])
                response = ask(args.url, args.model, instruction, prompt, args.answer_format, args.reasoning_off)
                answers[arm] = response
                choice = response["choice"]
                switch = decision.expected != decision.old_expected
                counts = totals[arm]
                counts.update(calls=1, exact=int(choice == decision.expected), invalid=int(choice is None),
                              length_stops=int(response["finish_reason"] == "length"),
                              stale_label=int(choice == decision.old_expected), switch_items=int(switch),
                              switch_exact=int(switch and choice == decision.expected),
                              seconds=response["seconds"])
            rows.append({"case": case_id, "request": decision.prompt, "operation": decision.mode,
                         "expected": decision.expected, "before": decision.old_expected, "responses": answers})
        print(args.model, case_id, {k: v["exact"] for k, v in totals.items()}, flush=True)
    return {"model": args.model, "worlds": args.worlds, "instruction": instruction, "answer_format": args.answer_format,
            "reasoning_off": args.reasoning_off,
            "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "totals": totals, "rows": rows}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("output", type=Path)
    parser.add_argument("--worlds", default=8, type=int)
    parser.add_argument("--answer-format", choices=("schema", "literal"), default="schema")
    parser.add_argument("--reasoning-off", action="store_true")
    parser.add_argument("--url", default="http://127.0.0.1:1234/v1/chat/completions")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8")
