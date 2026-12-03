"""Measure Qwen cache-placement effects at matched native BF16 edit norms."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from bench_qwen_answer_free_edits import FIT, contains_answer, fit, placement, probe_batch
from qwen_attention_code_edit import Site, code_records
from qwen_attention_write_transfer import CONTEXTS, FIXTURES, cache_delta, context, unchanged
from qwen_continuation_aware_edit import with_delay
from qwen_donor_free_attention import readouts
from qwen_reversible_attention import norm, selected_cache
from trace_qwen_memory_edit import Experiment
from visuaml.fast_weights import bounded_step


DOSES = (8., 14., 20.)
PRIMARY = 14.
HELD = ("\nBy noon, a visitor had signed the register.",
        "\nThe hallway lights flickered. Then the building went quiet.",
        "\nAnother folder appeared at the front desk.")
FIELDS = ("conv_states", "recurrent_states", "keys", "values")
LABELS = ("notebook", "archive", "country")
MATCH_TOLERANCE = .002
BATCH_TIE = .25


def linear_direction(exp, base, records, cases):
    shape = (len(records), exp.model.config.text_config.head_dim)
    scores, jac = probe_batch(exp, base, records, cases, np.zeros(shape, dtype=np.float32), True)
    target = len(cases[0][2][1])
    guarded = (scores[:, target:] >= .125).all(axis=0)
    weakest = scores.min(axis=0)
    point, residual = bounded_step(jac[:target], weakest[:target], jac[target:][guarded],
                                   np.zeros(int(guarded.sum())), .5, 1e4)
    point = point.reshape(shape).astype(np.float32)
    unit = point.flatten() / max(norm(point), 1e-12)
    return point, {"initial_margins": weakest.tolist(), "target_tokens": target,
                   "per_unit_margin_slopes": (jac @ unit).tolist(), "linear_residual": residual}


@torch.no_grad()
def norm_matched_cache(exp, base, records, case, direction, requested):
    """Adjust the raw scale against the realized norm after BF16 storage."""
    size = norm(direction)
    if size < 1e-8:
        return base, 0.
    scale = requested / size
    for _ in range(6):
        candidate = selected_cache(exp, base, records, case, (scale * direction).astype(np.float32))
        realized = float(cache_delta(base, candidate, records, case[-1]).norm().item())
        if abs(realized/requested - 1) <= MATCH_TOLERANCE:
            return candidate, realized
        if realized == 0:
            break
        scale *= requested / realized
    raise RuntimeError("Could not match the post-quantization edit norm.")


def stacked_caches(exp, caches):
    out = exp.repeat_cache(caches[0], 1)
    for i, layer in enumerate(out.layers):
        for field in FIELDS:
            if getattr(layer, field, None) is not None:
                setattr(layer, field, torch.cat([getattr(c.layers[i], field) for c in caches]))
    return out


@torch.no_grad()
def greedy_batch(exp, caches, suffix, case):
    """Batch greedy readouts and confirm full passes or ties with serial replay."""
    amount = len(caches)
    cache = stacked_caches(exp, caches)
    if suffix:
        cache = exp.replay(suffix, cache, amount).past_key_values
    for layer in cache.layers:
        for field in FIELDS:
            v = getattr(layer, field, None)
            if v is not None:
                setattr(layer, field, v.repeat_interleave(3, dim=0))
    known = (case[2][1], case[2][0], case[3])
    queries = case[4]
    horizon = max(len(q) + len(y) - 1 for q, y in zip(queries, known, strict=True))
    inputs = torch.zeros((amount, 3, horizon), dtype=torch.long, device=exp.device)
    outputs = [torch.empty((amount, len(y)), dtype=torch.long, device=exp.device) for y in known]
    gaps = [torch.empty((amount, len(y)), dtype=torch.float32, device=exp.device) for y in known]
    first_margins = [None] * 3
    for i, q in enumerate(queries):
        inputs[:, i, :len(q)] = torch.as_tensor(q, device=exp.device)
    for t in range(horizon):
        result = exp.step(inputs[:, :, t].reshape(-1, 1), cache)
        cache = result.past_key_values
        logits = result.logits[:, -1].reshape(amount, 3, -1).float()
        for i, (q, expected) in enumerate(zip(queries, known, strict=True)):
            j = t - len(q) + 1
            if 0 <= j < len(expected):
                scores = logits[:, i]
                top, ids = scores.topk(2, dim=-1)
                # Native argmax has deterministic vocabulary-order tie handling.
                token = scores.argmax(dim=-1)
                outputs[i][:, j] = token
                gaps[i][:, j] = top[:, 0] - top[:, 1]
                if j == 0:
                    rival = torch.where(ids[:, 0] == expected[0], top[:, 1], top[:, 0])
                    first_margins[i] = scores[:, expected[0]] - rival
                if j + 1 < len(expected):
                    inputs[:, i, t+1] = token
    tokens = [o.cpu().tolist() for o in outputs]
    margin = [m.cpu().tolist() for m in first_margins]
    unstable = torch.stack([g.amin(dim=1) for g in gaps]).amin(dim=0).cpu().tolist()
    rows = []
    for k, source in enumerate(caches):
        batch = {name: {"tokens": tokens[i][k], "exact": tokens[i][k] == expected,
                        "first_margin": margin[i][k]}
                 for i, (name, expected) in enumerate(zip(LABELS, known, strict=True))}
        serial = None
        if unstable[k] <= BATCH_TIE or all(v["exact"] for v in batch.values()):
            active = exp.replay(suffix, exp.repeat_cache(source, 1)).past_key_values if suffix else source
            serial = readouts(exp, active, case)
        rows.append({"reads": serial if serial is not None else batch,
                     "min_batch_gap": unstable[k], "serial": serial is not None,
                     "batch_token_disagreed": serial is not None and
                     any(serial[k]["tokens"] != batch[k]["tokens"] for k in LABELS)})
    return rows


def report_totals(rows):
    totals = {}
    for row in rows:
        for mode, result in row.get("trials", {}).items():
            for arm, records in result.items():
                key = f"{row['cohort']}.{mode}.{arm}"
                d = totals.setdefault(key, dict(n=0, joint=0, target=0, guards=0, serial=0, disagreed=0))
                for record in records["held_out"]:
                    reads = record["reads"]
                    d["n"] += 1
                    d["joint"] += all(r["exact"] for r in reads.values())
                    d["target"] += reads["notebook"]["exact"]
                    d["guards"] += reads["archive"]["exact"] and reads["country"]["exact"]
                    d["serial"] += record["serial"]
                    d["disagreed"] += record["batch_token_disagreed"]
    return totals


def trial(exp, records, base, rebuilt, case, mode):
    placements = {label: placement(case, label == "recent") for label in ("notebook", "recent")}
    geometry, directions = {}, {}
    for name, placed in placements.items():
        calibrate = [placed, with_delay(placed, exp.ids(FIT))]
        tick = perf_counter()
        point, details = (linear_direction if mode == "linear" else fit)(exp, base, records, calibrate)
        directions[name] = point
        geometry[name] = {**details, "seconds": perf_counter() - tick}
    arms = {"clean": {"realized_dose": 0., "held_out": []},
            "rebuilt": {"realized_dose": None, "held_out": []}}
    caches = [base, rebuilt]
    doses = DOSES if mode == "linear" else (PRIMARY,)
    for where, placed in placements.items():
        for dose in doses:
            for learned in ((where, "notebook" if where == "recent" else "recent")
                            if dose == PRIMARY else (where,)):
                name = f"{where}.from_{learned}.{dose:g}"
                staged, realized = norm_matched_cache(exp, base, records, placed, directions[learned], dose)
                arms[name] = {"realized_dose": realized, "held_out": []}
                caches.append(staged)
    for held in HELD:
        suffix = exp.ids(held)
        if contains_answer(exp, suffix, case[2][1]):
            raise ValueError("Held-out text contains the replacement.")
        condition = greedy_batch(exp, caches, suffix, case)
        for arm, value in zip(arms.values(), condition, strict=True):
            arm["held_out"].append(value)
    return geometry, arms


def run(args):
    torch.set_num_threads(1)
    raw = args.footprint.read_bytes()
    source = json.loads(raw)
    tokenizer = sha256((args.checkpoint / "tokenizer.json").read_bytes()).hexdigest()
    if (source["checkpoint"], source["tokenizer_sha256"]) != (args.checkpoint.name, tokenizer):
        raise ValueError("Checkpoint or tokenizer changed.")
    records = code_records(tuple(Site(r["layer"], r["head"], r["region"], tuple(r["fields"]))
                                 for r in source["selected_before_pruning"]))
    if {s.region for s in records} != {"first", "second"} or len(set(records)) != len(records):
        raise ValueError("Expected distinct frozen records at two token positions.")
    exp = Experiment(args.checkpoint, args.device)
    exp.model.requires_grad_(False)
    rows = []
    report = {"checkpoint": args.checkpoint.name, "tokenizer_sha256": tokenizer,
              "footprint_sha256": sha256(raw).hexdigest(),
              "tool_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
              "solver_sha256": sha256(Path(__file__).with_name("bench_qwen_answer_free_edits.py").read_bytes()).hexdigest(),
              "doses": DOSES, "primary": PRIMARY, "tie_threshold": BATCH_TIE,
              "native_norm_relative_tolerance": MATCH_TOLERANCE, "holdout": HELD,
              "fit_text": FIT, "device": args.device, "rows": rows}
    for fixture in FIXTURES:
        subject = fixture[0]
        for variant, header, distractor in CONTEXTS:
            is_chile = (subject, variant) == ("Chile", "same_offset")
            row = {"subject": subject, "context": variant,
                   "cohort": "prior_case" if is_chile else "comparison"}
            rows.append(row)
            item = context(exp, fixture, header, distractor)
            if item is None:
                row["excluded"] = "token boundaries"
                continue
            case, old_ids = item
            if (contains_answer(exp, case[1][0], case[2][1])
                    or contains_answer(exp, exp.ids(FIT), case[2][1])):
                raise ValueError("The unedited prompt or the neutral fit text contains the replacement.")
            with torch.no_grad():
                base, rebuilt = (exp.prefill(tokens) for tokens in case[1])
                eligibility = readouts(exp, base, case)
            row["eligibility"] = eligibility
            if not unchanged(eligibility, old_ids):
                row["excluded"] = "native clean recall"
                print(subject, variant, row["excluded"], flush=True)
                continue
            row["trials"], row["geometry"] = {}, {}
            for mode in (("linear", "fitted") if is_chile else ("linear",)):
                geom, result = trial(exp, records, base, rebuilt, case, mode)
                row["geometry"][mode], row["trials"][mode] = geom, result
                report["totals"] = report_totals(rows)
                temporary = args.output.with_suffix(".next.json")
                temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
                temporary.replace(args.output)
                print(subject, variant, mode,
                      {name: sum(all(r["exact"] for r in p["reads"].values()) for p in measured["held_out"])
                       for name, measured in result.items()
                       if name in ("clean", "rebuilt", "notebook.from_notebook.14", "recent.from_recent.14")},
                      flush=True)
    report["totals"] = report_totals(rows)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("checkpoint", "footprint", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--device", default="cuda")
    run(p.parse_args())
