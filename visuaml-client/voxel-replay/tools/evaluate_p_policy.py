"""Benchmark policy resolution with a local, fixed language model."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from math import log
from pathlib import Path
import random
import re
from statistics import mean
from time import perf_counter
from urllib.request import Request, urlopen

from evaluate_j_search import digest, write
from versioned_policy_cases import CONFIRMATION, DEVELOPMENT, ROLES, suite

ARMS = ("retrieval", "resolver", "resolver_model", "static_link_model", "visuaml")
CODES = (*ROLES, "abstain")
ID = re.compile(r"\[(D\d{3})\]")
ROLE = re.compile(r"^Approver: (" + "|".join(ROLES) + r")\.", re.I)
TOKENS = re.compile(r"[a-z0-9]+")
SCHEMA = {
    "type": "object",
    "properties": {
        "role": {"type": "string", "enum": list(CODES)},
        "sources": {"type": "array", "items": {"type": "string"}, "maxItems": 4},
    },
    "required": ["role", "sources"],
    "additionalProperties": False,
}


def terms(text):
    return TOKENS.findall(text.lower())


def bm25(case, count=8):
    docs = case.documents
    words = [Counter(terms(d.render())) for d in docs]
    length = mean(map(lambda w: sum(w.values()), words))
    query = Counter(terms(case.question + " " + case.topic))
    idf = {
        t: log(1 + (len(docs) - n + 0.5) / (n + 0.5))
        for t in query
        for n in (sum(t in w for w in words),)
    }
    scored = []
    for d, w in zip(docs, words, strict=True):
        norm = 1.3 * (0.25 + 0.75 * sum(w.values()) / length)
        s = sum(
            idf[t] * (1 + log(q)) * w[t] * 2.3 / (w[t] + norm)
            for t, q in query.items()
            if t in w
        )
        scored.append((s, d.id, d))
    return [d for _, _, d in sorted(scored, reverse=True)[:count]]


def applicable(case, doc):
    return (
        doc.scope in (case.scope, "all")
        and doc.start <= case.asof
        and (doc.end is None or case.asof < doc.end)
    )


def governing(case):
    usable = [
        d for d in case.documents if d.authority == "binding" and applicable(case, d)
    ]
    if not usable:
        return []
    priority = max((d.scope != "all", d.start) for d in usable)
    return sorted(
        (d for d in usable if (d.scope != "all", d.start) == priority),
        key=lambda d: d.id,
    )


def explicit(d):
    hit = ROLE.match(d.text)
    return hit.group(1).lower() if hit else None


def resolve(case, anchors):
    if not anchors:
        return None
    roles = {explicit(d) for d in anchors}
    if None in roles:
        return None
    role = next(iter(roles)) if len(roles) == 1 else "abstain"
    return {"role": role, "sources": [d.id for d in anchors]}


def ref_chain(case, anchors):
    """Compile only a single, explicit, applicable binding pointer at each step."""
    if len(anchors) != 1:
        return None
    docs = {d.id: d for d in case.documents}
    seen = []
    node = anchors[0]
    traversed = False
    while node.id not in seen:
        seen.append(node.id)
        target = ID.findall(node.text)
        if explicit(node) and not target and traversed:
            return {"role": explicit(node), "sources": seen}
        normative = node.text.startswith(
            (
                "For this team the decision is delegated to ",
                "The dispatcher routes this team by ",
                "Follow [",
                "This amendment directs sign-off to the desk named in ",
            )
        )
        if len(target) != 1 or explicit(node) or not normative:
            break
        traversed = True
        fetch = docs.get(target[0])
        if fetch is None:
            return {"role": "abstain", "sources": seen}
        if fetch.authority != "incorporated" or not applicable(case, fetch):
            break
        node = fetch
    return None


def distinct(documents):
    return list({d.id: d for d in documents}.values())


def routed_context(case, anchors):
    """Provide an applicable context for unresolved cases with lexical backfill."""
    pool = bm25(case, len(case.documents))
    annexes = [d for d in pool if applicable(case, d) and d.authority == "incorporated"]
    current = [d for d in pool if applicable(case, d) and d.authority == "binding"]
    return distinct([*anchors, *annexes, *current, *pool])[:6]


def parse(raw):
    try:
        obj = json.loads(
            raw.strip()
            .removeprefix("```json")
            .removeprefix("```")
            .removesuffix("```")
            .strip()
        )
        role, sources = obj["role"], obj["sources"]
    except (ValueError, TypeError, KeyError):
        return None
    if (
        role not in CODES
        or not isinstance(sources, list)
        or not all(isinstance(x, str) for x in sources)
    ):
        return None
    return {"role": role, "sources": sources}


def model_request(backend, name, case, documents):
    prompt = (
        "Resolve one policy question using the packet below. A binding rule applies only "
        "inside its date interval and scope. A specific team rule overrides a general rule. "
        "An incorporated document is evidence only when a binding rule refers to it. "
        "Follow each governing link. Drafts and guidance have no authority. If the required "
        "record is missing, cite the binding rule that requires it. If binding rules "
        "conflict and have equal priority, cite both. Use the role abstain in both cases. "
        "Return the approver role and the complete set of governing document IDs as sources. "
        + "\n\nPacket:\n"
        + "\n\n".join(d.render() for d in documents)
        + "\n\nQuestion: "
        + case.question
    )
    schema = {
        **SCHEMA,
        "properties": {
            **SCHEMA["properties"],
            "sources": {
                "type": "array",
                "items": {"type": "string", "enum": [d.id for d in documents]},
                "maxItems": 4,
            },
        },
    }

    if backend == "ollama":
        url = "http://127.0.0.1:11434/api/generate"
        body = {
            "model": name,
            "prompt": prompt,
            "think": False,
            "stream": False,
            "format": schema,
            "options": {"temperature": 0, "num_predict": 96, "num_ctx": 3072},
        }
    else:
        url = "http://127.0.0.1:1234/v1/chat/completions"
        body = {
            "model": name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": 192,
            "stream": False,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "policy", "strict": True, "schema": schema},
            },
        }
    t = perf_counter()
    req = Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urlopen(req, timeout=85) as response:
        raw = json.load(response)
    seconds = perf_counter() - t
    if backend == "ollama":
        output = raw.get("response", "")
        stats = {
            k: raw.get(k, 0)
            for k in (
                "load_duration",
                "prompt_eval_duration",
                "eval_duration",
                "prompt_eval_count",
                "eval_count",
            )
        }
    else:
        output = raw["choices"][0]["message"].get("content") or ""
        stats = raw.get("usage", {})
    return parse(output), {
        "api_seconds": seconds,
        "raw": output,
        "stats": stats,
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
    }


def decision(arm, case, learned, backend, model):
    anchors = governing(case)
    model_stats = None
    direct = None if arm == "retrieval" else resolve(case, anchors)
    if direct is not None or arm == "resolver":
        return direct, "resolver", [], model_stats
    if arm == "static_link_model" or (arm == "visuaml" and learned["compile_links"]):
        answer = ref_chain(case, anchors)
        if answer is not None:
            return answer, "explicit_chain", [], model_stats
    if arm == "visuaml" and learned["route_context"]:
        docs = routed_context(case, anchors)
    elif arm == "retrieval":
        docs = bm25(case)
    else:
        docs = distinct([*anchors, *bm25(case)])[:8]
    answer, model_stats = model_request(backend, model, case, docs)
    return answer, "model", [d.id for d in docs], model_stats


def score(result, case):
    role = bool(result and result["role"] == case.answer)
    citations = bool(result and set(result["sources"]) == set(case.sources))
    return {"role": role, "evidence": citations, "joint": role and citations}


def learn(backend, model, workspace):
    start = perf_counter()
    records = []
    for c in suite(DEVELOPMENT, True):
        if resolve(c, governing(c)) is not None:
            continue
        compiled = ref_chain(c, governing(c))
        base = decision("resolver_model", c, {}, backend, model)
        routed = decision(
            "visuaml",
            c,
            {"compile_links": False, "route_context": True},
            backend,
            model,
        )
        records.append(
            {
                "id": c.id,
                "compile": None if compiled is None else score(compiled, c),
                "baseline": score(base[0], c),
                "routed": score(routed[0], c),
                "baseline_model": base[-1],
                "routed_model": routed[-1],
            }
        )
    valid = [r["compile"]["joint"] for r in records if r["compile"] is not None]
    result = {
        "compile_links": len(valid) >= 3 and all(valid),
        "route_context": sum(r["routed"]["joint"] for r in records)
        >= sum(r["baseline"]["joint"] for r in records),
        "seconds": perf_counter() - start,
        "records": records,
    }
    write(workspace / "calibration.json", result)
    return result


def run(args):
    root = args.directory
    root.mkdir(parents=True, exist_ok=True)
    plan = root / "frozen.json"
    if plan.exists():
        raise FileExistsError(plan)
    if args.calibration:
        learned = json.loads(args.calibration.read_text(encoding="utf8"))
    else:
        learned = learn(args.backend, args.model, root)
    seeds = CONFIRMATION if args.full else tuple(CONFIRMATION[i] for i in (0, 1))
    tasks = suite(seeds, True)
    fixture = root / "cases.json"
    write(fixture, [asdict(c) for c in tasks])
    write(
        plan,
        {
            "backend": args.backend,
            "checkpoint": args.model,
            "full": args.full,
            "seeds": seeds,
            "arms": ARMS,
            "cases_sha": digest(fixture),
            "learned": learned,
            "acquisition": "synthetic labels",
            "source": {
                f.name: digest(f)
                for f in (
                    Path(__file__),
                    Path(__file__).with_name("versioned_policy_cases.py"),
                )
            },
        },
    )
    rows = []
    with (root / "requests.jsonl").open("w", encoding="utf8") as log:
        for i, case in enumerate(tasks):
            order = list(ARMS)
            random.Random(150007 + i).shuffle(order)
            pending = []
            for arm in order:
                start = perf_counter()
                try:
                    answer, route, ids, stats = decision(
                        arm, case, learned, args.backend, args.model
                    )
                    error = None
                except (OSError, ValueError, KeyError, IndexError) as exc:
                    answer, route, ids, stats = None, "error", [], None
                    error = str(exc)
                row = {
                    "id": case.id,
                    "workload": case.workload,
                    "kind": case.kind,
                    "arm": arm,
                    "output": answer,
                    "route": route,
                    "context": ids,
                    "model": stats,
                    "error": error,
                    "seconds": perf_counter() - start,
                }
                pending.append((row, answer))
                log.write(json.dumps(row, allow_nan=False) + "\n")
                log.flush()
            for row, answer in pending:
                start = perf_counter()
                scored = score(answer, case)
                rows.append(
                    {**row, **scored, "verification_seconds": perf_counter() - start}
                )
            print(args.model, case.id, flush=True)
    summary = {}
    for arm in ARMS:
        rs = [r for r in rows if r["arm"] == arm]
        summary[arm] = {
            k: mean(r[k] for r in rs) for k in ("role", "evidence", "joint")
        }
        summary[arm].update(
            n=len(rs),
            errors=sum(r["error"] is not None for r in rs),
            calls=sum(r["route"] in ("model", "error") for r in rs),
            routes=dict(Counter(r["route"] for r in rs)),
            seconds=sum(r["seconds"] + r["verification_seconds"] for r in rs),
        )
    write(
        root / "results.json",
        {"frozen_sha": digest(plan), "rows": rows, "summary": summary},
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--backend", choices=("ollama", "lmstudio"), required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--calibration", type=Path)
    p.add_argument("--full", action="store_true")
    run(p.parse_args())
