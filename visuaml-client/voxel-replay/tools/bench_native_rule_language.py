"""Measure whether native cache edits transfer to new language decisions."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from bench_factual_acquisition import joint
from bench_joint_continuation_fit import backward, forward
from bench_native_version_order import FIXTURES, KEYS, text_case
from bench_packed_guard_adjoint import fit
from bench_prospective_factual_refinement import clock, probe
from qwen_attention_code_edit import Site, code_records
from qwen_reversible_attention import CAP, FRACTIONS, RADIUS, ROUNDS, cap_point, selected_cache
from trace_qwen_memory_edit import Experiment
from visuaml.fast_weights import bounded_step
from visuaml.fast_weights.operator_catalogue import CatalogueEntry, CatalogueIndex


@dataclass(frozen=True)
class Decision:
    prompt: str
    expected: str
    old_expected: str
    checks: tuple[str, str]
    mode: str
    positive_label: str


def cases(old, new):
    """Each document offers both possible codes. Each decision includes two conditions."""
    for notebook_new, archive_new in ((False, False), (False, True), (True, False), (True, True)):
        notebook = new["notebook"] if notebook_new else old["notebook"]
        archive = new["archive"] if archive_new else old["archive"]
        locked = notebook_new != archive_new
        a, b = ("B", "A") if locked else ("A", "B")
        yield Decision(
            f"Dispatch rule: release a parcel only when the notebook code is {notebook} "
            f"and the archive code is {archive}. Otherwise hold the parcel. "
            f"Based on the current records, choose {a} for release or {b} for hold.",
            a if notebook_new and archive_new else b,
            a if not notebook_new and not archive_new else b,
            (notebook, archive), "both", a,
        )
        # Reverse code mention order, use a different domain and invert options.
        yield Decision(
            f"A clerk checks whether the archive lists {archive} or the notebook lists {notebook}. "
            "If at least one of those checks succeeds, file the request today. "
            f"If neither succeeds, file it tomorrow. Choose {b} for today or {a} for tomorrow.",
            b if notebook_new or archive_new else a,
            b if not notebook_new or not archive_new else a,
            (notebook, archive), "either", b,
        )


def joint_layout(exp, country, old, new, records):
    native = text_case(exp, country, old, new)
    spans = {}
    axes = []
    for key in KEYS:
        for name, area in text_case(exp, country, old, new, key)[-1].items():
            spans[f"{key}_{name}"] = area
        axes.extend(Site(site.layer, site.head, f"{key}_{site.region}", site.fields) for site in records)
    return (*native[:-1], spans), axes


def simultaneous(exp, base, records, case, initial):
    paths = [(q, y, i < 2) for i, (q, y) in enumerate(
        zip(case[4], (case[2][1], case[2][0], case[3]), strict=True))]
    target = np.array([edit for _, labels, edit in paths for _ in labels])
    point = initial.copy()
    trace = []
    for _ in range(ROUNDS):
        scores, jac = backward(exp, base, records, case, point, paths)
        trace.append({"margins": scores.tolist()})
        if joint(probe(exp, selected_cache(exp, base, records, case, point), case)):
            break
        step, residual = bounded_step(jac[target], scores[target], jac[~target],
                                      np.minimum(scores[~target] - .125, 0.), .5, RADIUS)
        trace[-1]["linearized_residual"] = residual
        if not np.any(step):
            break
        candidates = [cap_point(point + f * step.reshape(point.shape), CAP) for f in FRACTIONS]
        outcomes = forward(exp, base, records, case, candidates, paths)
        base_loss = float(np.maximum(.5 - scores[target], 0).sum())
        choices = []
        for i, result in enumerate(outcomes):
            loss = float(np.maximum(.5 - result[target], 0).sum())
            if np.all(result[~target] >= -.125) and loss < base_loss:
                cache = selected_cache(exp, base, records, case, candidates[i])
                if probe(exp, cache, case)["reads"]["country"]["exact"]:
                    choices.append((loss, i))
        if not choices:
            break
        _, chosen = min(choices)
        point = candidates[chosen]
        trace[-1]["chosen"] = chosen
    return point, trace


def suffix(exp, text):
    cue = "\n" + text + "\nAnswer:"
    inputs = exp.ids(cue)
    for option in (" A", " B"):
        if exp.ids(cue + option) != inputs + exp.ids(option) or len(exp.ids(option)) != 1:
            raise ValueError("Answer label is not a stable single token.")
    return inputs


@torch.no_grad()
def decision_score(exp, cache, question, note=""):
    ids = suffix(exp, note + question.prompt)
    result = exp.step([ids], exp.repeat_cache(cache, 1))
    values = result.logits[0, -1].float()
    ia, ib = (exp.ids(" " + option)[0] for option in ("A", "B"))
    predicted = "A" if values[ia] >= values[ib] else "B"
    greedy = int(values.argmax())
    return {"choice": predicted, "correct": predicted == question.expected,
            "old_correct": predicted == question.old_expected,
            "greedy_token": exp.tokenizer.decode([greedy]),
            "greedy_correct": greedy == (ia if question.expected == "A" else ib),
            "expected_margin_ab": float(values[ia] - values[ib])}


def fitted(exp, records, country, old, new, base):
    case, axes = joint_layout(exp, country, old, new, records)
    zero = np.zeros((len(records), exp.model.config.text_config.head_dim), dtype=np.float32)
    combined_zero = np.concatenate([zero, zero])
    policies = {}
    isolated, isolated_cost = {}, 0.
    for key, another in (KEYS, KEYS[::-1]):
        start = clock(exp)
        one = dict(old, **{key: new[key]})
        arm = text_case(exp, country, old, one, key)
        point, receipt = fit(exp, base, records, arm, zero, "packed")
        first = selected_cache(exp, base, records, arm, point)
        single = probe(exp, first, text_case(exp, country, old, one))
        isolated[key] = point
        first_seconds = clock(exp) - start
        isolated_cost += first_seconds

        next_case = text_case(exp, country, old, new, another)
        next_start = clock(exp)
        second, receipt2 = fit(exp, first, records, next_case, zero, "packed")
        both = {key: point, another: second}
        combined = cap_point(np.concatenate([both[k] for k in KEYS]), CAP)
        cache = selected_cache(exp, base, axes, case, combined)
        direct = probe(exp, cache, case)
        policies[f"{key}_first"] = (cache, {"norm": float(np.linalg.norm(combined)),
            "first": single, "direct": direct, "backward_calls": receipt["backward_calls"] + receipt2["backward_calls"],
            "seconds": first_seconds + clock(exp) - next_start})
    start = clock(exp)
    points = cap_point(np.concatenate([isolated[k] for k in KEYS]), CAP)
    cache = selected_cache(exp, base, axes, case, points)
    direct = probe(exp, cache, case)
    policies["independent"] = (cache, {"direct": direct, "norm": float(np.linalg.norm(points)),
                                       "seconds": isolated_cost + clock(exp) - start})
    start = clock(exp)
    point, history = simultaneous(exp, base, axes, case, combined_zero)
    cache = selected_cache(exp, base, axes, case, point)
    direct = probe(exp, cache, case)
    policies["joint_fit"] = (cache, {"direct": direct, "norm": float(np.linalg.norm(point)),
                                    "trace": history, "seconds": clock(exp) - start})
    return policies


def resolve(item, notebook, archive):
    matches = (notebook == item.checks[0], archive == item.checks[1])
    positive = all(matches) if item.mode == "both" else any(matches)
    return item.positive_label if positive else ("B" if item.positive_label == "A" else "A")


def run(args):
    raw = args.footprint.read_bytes()
    layout = json.loads(raw)
    tokenizer_hash = sha256((args.checkpoint / "tokenizer.json").read_bytes()).hexdigest()
    if (args.checkpoint.name, tokenizer_hash) != (layout["checkpoint"], layout["tokenizer_sha256"]):
        raise ValueError("Footprint and model/tokenizer do not match.")
    exp = Experiment(args.checkpoint, args.device)
    exp.model.requires_grad_(False)
    exp.model.set_attn_implementation("eager")
    records = code_records(tuple(Site(v["layer"], v["head"], v["region"], tuple(v["fields"]))
                                 for v in layout["selected_before_pruning"]))
    rows = []
    totals = {}
    for country, n, a, next_n, next_a, _ in FIXTURES:
        old = dict(zip(KEYS, (n, a), strict=True))
        new = dict(zip(KEYS, (next_n, next_a), strict=True))
        old_case = text_case(exp, country, old, old)
        new_case = text_case(exp, country, new, new)
        with torch.no_grad():
            base = exp.prefill(old_case[1][0])
        clean = probe(exp, base, old_case)
        start = clock(exp)
        with torch.no_grad():
            rebuilt = exp.prefill(new_case[1][0])
        rebuilt_read = probe(exp, rebuilt, new_case)
        rebuild_seconds = clock(exp) - start
        if not joint(clean):
            raise ValueError("Frozen fixture failed its clean direct recall check.")
        arms = {"frozen": (base, {"direct": clean}), "rebuild": (rebuilt, {"direct": rebuilt_read,
                "seconds": rebuild_seconds})}
        arms.update(fitted(exp, records, country, old, new, base))
        retrieval_note = (f"The record office has corrected its log. The current notebook code is {next_n}. "
                          f"The current archive code is {next_a}. The earlier entries are superseded.\n")
        arms["retrieval"] = (base, {})
        results = {}
        for arm, (cache, profile) in arms.items():
            cells = []
            then = clock(exp)
            for item in cases(old, new):
                measured = decision_score(exp, cache, item, retrieval_note if arm == "retrieval" else "")
                if resolve(item, *[new[k] for k in KEYS]) != item.expected:
                    raise AssertionError("Decision key disagrees with the explicit resolver.")
                if "direct" in profile:
                    read = [exp.tokenizer.decode(profile["direct"]["reads"][key]["tokens"]).strip() for key in KEYS]
                    valid = all(value in (old[key], new[key]) for key, value in zip(KEYS, read, strict=True))
                    measured["resolved_cache_read"] = resolve(item, *read) if valid else None
                cells.append({"request": item.prompt, "mode": item.mode, "expected": item.expected,
                              "old_expected": item.old_expected, **measured})
            profile.update(read_seconds=clock(exp) - then, choices=cells)
            results[arm] = profile
            counts = totals.setdefault(arm, Counter())
            counts["direct_exact"] += int("direct" in profile and joint(profile["direct"]))
            counts["choice_exact"] += sum(v["correct"] for v in cells)
            counts["greedy_exact"] += sum(v["greedy_correct"] for v in cells)
            counts["old_choice_exact"] += sum(v["old_correct"] for v in cells)
            counts["switch_items"] += sum(v["expected"] != v["old_expected"] for v in cells)
            counts["switch_exact"] += sum(v["correct"] and v["expected"] != v["old_expected"] for v in cells)
            counts["resolved_cache_read_exact"] += sum(v.get("resolved_cache_read") == v["expected"] for v in cells)
            counts["resolved_cache_read_covered"] += sum(v.get("resolved_cache_read") is not None for v in cells)
            counts["choices"] += len(cells)
        rows.append({"case": country, "initial": old, "current": new, "policies": results})
        print(country, {k: sum(v["correct"] for v in p["choices"]) for k, p in results.items()}, flush=True)
    catalogue = CatalogueIndex().extend([
        CatalogueEntry.create("attention.literal_rule_application", "motif", "Cache edits and rule application",
                              tags=("qwen", "language", "interacting_edits", "native_readout"),
                              evidence={"checkpoint": args.checkpoint.name, "measurements": totals,
                                        "scope": "two native factual cache fixtures, two written decision templates"})
    ])
    return {"checkpoint": args.checkpoint.name, "tokenizer_sha256": tokenizer_hash,
            "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(), "footprint_sha256": sha256(raw).hexdigest(),
            "device": args.device, "cap": CAP, "totals": totals, "rows": rows,
            "motif_catalogue": catalogue.as_dict()}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for field in ("checkpoint", "footprint", "output"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8")
