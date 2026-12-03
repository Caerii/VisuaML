"""Trace matched Qwen attention-cache edits after a distractor, with frozen holdouts."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
from itertools import combinations
import hashlib
import json
from pathlib import Path
from statistics import fmean

import torch

from trace_qwen_memory_edit import Experiment


ARCHIVE = "\nArchive code:"
NOTEBOOK = "\nNotebook code:"
COUNTRY = "\nThe country is"
DISTRACTORS = (
    "\nThe weather was mild. The lamp by the window is still on.",
    "\nA cyclist passed the bakery. Two birds landed near the fountain.",
)
LATER_DISTRACTOR = "\nA bell rang in the hall. Someone closed the shutters."
DISCOVERY = (
    ("France", "red moon", "blue star"), ("Japan", "blue star", "green door"),
    ("Spain", "green door", "black bird"), ("Italy", "black bird", "red moon"),
)
HOLDOUT = (
    ("Germany", "silver bell", "white cloud"), ("Greece", "gold leaf", "pink stone"),
    ("Ireland", "light rain", "dark wood"), ("Portugal", "soft wind", "bright sun"),
    ("Norway", "white cloud", "gold leaf"), ("Sweden", "pink stone", "silver bell"),
    ("Canada", "dark wood", "soft wind"), ("Brazil", "bright sun", "light rain"),
)
FIELDS = ("keys", "values")


@dataclass(frozen=True)
class Site:
    layer: int
    head: int
    region: str = "all"
    fields: tuple = FIELDS


def prepare(exp, subject, old, new, distractor, *, archive=None):
    archive = old if archive is None else archive
    stem = f"Archive code: {archive}.\nNotebook code:"
    suffix = f".\nThe country is {subject}." + distractor
    starts = exp.ids(stem)
    codes = tuple(exp.ids(" " + code) for code in (old, new))
    country = exp.ids(" " + subject)
    questions = tuple(exp.ids(text) for text in (NOTEBOOK, ARCHIVE, COUNTRY))
    texts = tuple(stem + " " + code + suffix for code in (old, new))
    prefixes = tuple(exp.ids(text) for text in texts)
    end_record = len(exp.ids(texts[0].removesuffix(distractor)))
    if (len(prefixes[0]) != len(prefixes[1]) or any(len(code) != 2 for code in codes)
            or codes[0] == codes[1] or not country
            or any(tokens[:len(starts) + 2] != starts + code for tokens, code in zip(prefixes, codes, strict=True))
            or not len(starts) + 2 < end_record < len(prefixes[0])
            or any(exp.ids(text + question) != tokens + query
                   for text, tokens in zip(texts, prefixes, strict=True)
                   for question, query in zip((NOTEBOOK, ARCHIVE, COUNTRY), questions, strict=True))):
        return None
    if any(left != right and i not in range(len(starts), len(starts) + 2)
           for i, (left, right) in enumerate(zip(*prefixes, strict=True))):
        return None
    return texts, prefixes, codes, country, questions, {
        "all": slice(None), "code": slice(len(starts), len(starts) + 2),
        "first": slice(len(starts), len(starts) + 1), "second": slice(len(starts) + 1, len(starts) + 2),
        "distractor": slice(end_record, end_record + 2),
        "distractor_first": slice(end_record, end_record + 1),
        "distractor_second": slice(end_record + 1, end_record + 2),
    }


def edit_cost(sites, spans, width):
    return sum(len(range(*spans[site.region].indices(spans["length"]))) * len(site.fields) * width for site in sites)


def edited_cache(exp, base, source, edits, spans):
    out = exp.repeat_cache(base, len(edits))
    for index, sites in enumerate(edits):
        for site in sites:
            positions = spans[site.region]
            for field in site.fields:
                target = getattr(out.layers[site.layer], field)
                donor = getattr(source.layers[site.layer], field)
                target[index, site.head, positions, :].copy_(donor[0, site.head, positions, :])
    return out


def generate_batch(exp, suffix, cache, expected, size):
    return generate_from_output(exp, exp.replay(suffix, cache, size), expected)


def generate_from_output(exp, out, expected):
    logits = out.logits[:, -1, :].float()
    vals, ids = logits.topk(2, dim=-1)
    margin = logits[:, expected[0]] - torch.where(ids[:, 0] == expected[0], vals[:, 1], vals[:, 0])
    token = logits.argmax(dim=-1, keepdim=True)
    tokens = [token]
    for _ in expected[1:]:
        out = exp.step(token, out.past_key_values)
        token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        tokens.append(token)
    ids = torch.cat(tokens, dim=1).tolist()
    return [{"tokens": row, "exact": row == expected, "first_margin": value}
            for row, value in zip(ids, margin.tolist(), strict=True)]


def evaluate(exp, base, donor, edits, case, batch, probes=(0,)):
    _, _, (old, new), country, questions, spans = case
    expected = (new, old, country)
    rows = [dict() for _ in edits]
    for probe in probes:
        for start in range(0, len(edits), batch):
            group = edits[start:start + batch]
            cache = edited_cache(exp, base, donor, group, spans)
            outputs = generate_batch(exp, questions[probe], cache, expected[probe], len(group))
            for row, outcome in zip(rows[start:start + batch], outputs, strict=True):
                row[("new", "archive", "country")[probe]] = outcome
    return rows


def load_cases(exp, fixtures, held, all_sites):
    accepted, receipts = [], []
    for subject, old, new in fixtures:
        case = prepare(exp, subject, old, new, DISTRACTORS[held])
        if case is None:
            receipts.append({"subject": subject, "old": old, "new": new, "excluded": "tokenization"})
            continue
        texts, (before, after), (old_ids, new_ids), country, questions, spans = case
        spans["length"] = len(before)
        recipient, donor = exp.prefill(before), exp.prefill(after)
        reference = evaluate(exp, donor, donor, [()], case, 1, (0, 1, 2))[0]
        clean = evaluate(exp, recipient, donor, [()], case, 1, (0, 1, 2))[0]
        full = evaluate(exp, recipient, donor, [all_sites], case, 1, (0, 1, 2))[0]
        eligible = (clean["new"]["tokens"] == old_ids and clean["archive"]["exact"] and clean["country"]["exact"]
                    and all(item["exact"] for item in reference.values()))
        receipt = {"subject": subject, "old": old, "new": new, "prefixes": texts,
                   "length": spans["length"], "code_positions": list(range(spans["code"].start, spans["code"].stop)),
                   "expected": {"new": new_ids, "archive": old_ids, "country": country},
                   "clean": clean, "intact_donor": reference, "all_attention": full, "eligible": eligible}
        receipts.append(receipt)
        if eligible:
            accepted.append((case, recipient, donor, receipt))
    return accepted, receipts


def summary(rows):
    return {"hits": sum(row["new"]["exact"] for row in rows), "mean_margin": fmean(row["new"]["first_margin"] for row in rows)}


def candidate_grid(sites, ranking):
    # Exhaust the single-site one/two-token, one/two-field options. The
    # multi-site grid combines full two-token groups under a frozen ranking.
    single = [(Site(s.layer, s.head, region, fields),) for s in sites
              for region in ("first", "second", "code") for fields in (("keys",), ("values",), FIELDS)]
    ordered = tuple(Site(site.layer, site.head, "code") for site in ranking)
    return list(dict.fromkeys(single + list(combinations(ordered[:6], 2))
                              + [ordered[:count] for count in range(2, len(ordered) + 1)] + [sites]))


def reader_replay(exp, cache, question, expected, width, assignments, clean=None):
    """Restore individual query-head outputs at the final recall cue."""
    by_layer = defaultdict(list)
    for row, (layer, head) in enumerate(assignments):
        if layer >= 0:
            by_layer[layer].append((row, head))
    captured = {}

    def hook(layer):
        token_index = 0

        def intercept(module, args):
            nonlocal token_index
            final_cue = token_index == len(question) - 1
            token_index += 1
            if not final_cue:
                return None
            values = args[0]
            if clean is None:
                captured[layer] = values[0, -1].detach().clone()
                return None
            values = values.clone()
            for row, head in by_layer[layer]:
                span = slice(head * width, (head + 1) * width)
                values[row, -1, span] = clean[layer][span]
            return (values, *args[1:])

        return intercept

    with ExitStack() as stack:
        for layer in by_layer:
            handle = exp.layers[layer].self_attn.o_proj.register_forward_pre_hook(hook(layer))
            stack.callback(handle.remove)
        size = len(assignments) if clean is not None else 1
        decoded = generate_batch(exp, question, exp.repeat_cache(cache, size), expected, size)
    return decoded, captured


def trace_readers(exp, data, selected, readers, width, batch):
    results = [[] for _ in readers]
    for case, recipient, donor, receipt in data:
        _, _, (_, target), _, questions, spans = case
        question = questions[0]
        _, clean = reader_replay(exp, recipient, question, target, width, readers)
        treated = edited_cache(exp, recipient, donor, [selected], spans)
        for start in range(0, len(readers), batch - 1):
            # An untouched row in the same CUDA batch controls numerical drift.
            group = [(-1, -1), *readers[start:start + batch - 1]]
            # The sentinel carries no hook and no restoration.
            rows, _ = reader_replay(exp, treated, question, target, width, group, clean)
            for bucket, changed in zip(results[start:start + len(group) - 1], rows[1:], strict=True):
                bucket.append({"subject": receipt["subject"], "patched": rows[0], "restored": changed,
                               "margin_removed": rows[0]["first_margin"] - changed["first_margin"]})
    return [{"layer": layer, "head": head, "mean_margin_removed": fmean(row["margin_removed"] for row in rows),
             "rows": rows} for (layer, head), rows in zip(readers, results, strict=True)]


def code_records(selected):
    if any(site.region == "all" for site in selected):
        raise ValueError("Record pruning requires a code-token edit.")
    return tuple(Site(s.layer, s.head, region, (field,)) for s in selected for field in s.fields
                 for region in (("first", "second") if s.region == "code" else (s.region,)))


def prune_records(exp, discovery, selected, batch):
    """Check all one- and two-record deletions at each accepted mask."""
    current = code_records(selected)
    stages = []
    while len(current) > 1:
        trials = [tuple(site for site in current if site not in removed)
                  for count in (2, 1) if count < len(current) for removed in combinations(current, count)]
        passed = [True] * len(trials)
        for case, recipient, donor, _ in discovery:
            pending = [i for i, accepted in enumerate(passed) if accepted]
            for i, row in zip(pending, evaluate(exp, recipient, donor, [trials[i] for i in pending], case, batch), strict=True):
                passed[i] = row["new"]["exact"]
        next_edit = None
        for trial, accepted in zip(trials, passed, strict=True):
            if not accepted:
                continue
            checks = [evaluate(exp, recipient, donor, [trial], case, 1, (0, 1, 2))[0]
                      for case, recipient, donor, _ in discovery]
            if all(all(readout["exact"] for readout in row.values()) for row in checks):
                next_edit = trial
                break
        stages.append({"records": len(current), "trials": len(trials), "update_screen_hits": sum(passed),
                       "retained_records": len(next_edit) if next_edit is not None else len(current)})
        print("Pruning", stages[-1], flush=True)
        if next_edit is None:
            break
        current = next_edit
    return current, stages


def audit_record_masks(exp, discovery, held, selected, batch, width):
    """Screen all 9-, 10- and 11-record submasks of the first footprint."""
    full = code_records(selected)
    candidates = [keep for count in range(len(full) - 3, len(full)) for keep in combinations(full, count)]
    screened = {count: sum(len(mask) == count for mask in candidates) for count in range(len(full) - 3, len(full))}
    for probe_group in ((0,), (1, 2)):
        for case, recipient, donor, _ in discovery:
            outcomes = evaluate(exp, recipient, donor, candidates, case, batch, probe_group)
            candidates = [mask for mask, row in zip(candidates, outcomes, strict=True)
                          if all(value["exact"] for value in row.values())]
    print("Record-mask discovery survivors", len(candidates), "of", sum(screened.values()), flush=True)
    measures = [[] for _ in candidates]
    for case, recipient, donor, receipt in held:
        for rows, outcome in zip(measures, evaluate(exp, recipient, donor, candidates, case, batch, (0, 1, 2)), strict=True):
            rows.append({"subject": receipt["subject"], **outcome})
        print("Compared masks on", receipt["subject"], flush=True)
    audits = [{"sites": [vars(site) for site in mask], "scalars": width * len(mask), "holdout": rows}
              for mask, rows in zip(candidates, measures, strict=True)]
    smallest = None
    if held:
        for mask, row in zip(candidates, audits, strict=True):
            if not all(all(case[probe]["exact"] for probe in ("new", "archive", "country")) for case in row["holdout"]):
                continue
            exact = [evaluate(exp, recipient, donor, [mask], case, 1, (0, 1, 2))[0]
                     for case, recipient, donor, _ in held]
            if all(all(probe["exact"] for probe in check.values()) for check in exact):
                smallest = {"sites": row["sites"], "scalars": row["scalars"], "single_row_verification": exact}
                break
    return {"screened_by_records": screened, "discovery_survivors": audits, "smallest_passing_submask": smallest}


def evaluate_frozen(exp, args, result, sites, layers, discovery, selected, width, query_heads):
    if args.trace_readers:
        readers = [(layer, head) for layer in layers for head in range(query_heads)]
        result["query_readers"] = trace_readers(exp, discovery, selected, readers, width, args.batch)
    held, holdout = load_cases(exp, HOLDOUT, True, sites)
    result["holdout"] = holdout
    if args.audit_record_masks:
        result["record_mask_audit"] = audit_record_masks(exp, discovery, held, selected, args.batch, width)
    region_map = {"first": "distractor_first", "second": "distractor_second", "code": "distractor"}
    sham = tuple(Site(s.layer, s.head, region_map.get(s.region, s.region), s.fields) for s in selected)
    for case, recipient, donor, receipt in held:
        checks = evaluate(exp, recipient, donor, [selected] + ([sham] if sham != selected else []), case, 1, (0, 1, 2))
        receipt["selected"] = checks[0]
        receipt["scalars"] = edit_cost(selected, case[-1], width)
        if len(checks) > 1:
            receipt["offsite_control"] = checks[1]
        if args.later_distractor:
            texts, prefix_ids, _, _, _, spans = case
            longer = tuple(exp.ids(LATER_DISTRACTOR + question) for question in (NOTEBOOK, ARCHIVE, COUNTRY))
            if any(exp.ids(text + LATER_DISTRACTOR + question) != tokens + suffix
                   for text, tokens in zip(texts, prefix_ids, strict=True)
                   for question, suffix in zip((NOTEBOOK, ARCHIVE, COUNTRY), longer, strict=True)):
                raise ValueError("Extra distractor changed the prompt boundary.")
            later_case = (*case[:4], longer, spans)
            receipt["later_distractor"] = evaluate(exp, recipient, donor, [selected], later_case, 1, (0, 1, 2))[0]
            receipt["later_distractor_clean"] = evaluate(exp, recipient, donor, [()], later_case, 1, (0, 1, 2))[0]
            receipt["later_distractor_donor"] = evaluate(exp, donor, donor, [()], later_case, 1, (0, 1, 2))[0]
        print("Held out", receipt["subject"], receipt["selected"]["new"]["exact"],
              receipt["selected"]["archive"]["exact"], flush=True)
    return {**result, "outcome": "measured"}


@torch.no_grad()
def run(args):
    exp = Experiment(args.checkpoint, args.device)
    config = exp.model.config.text_config
    layers = tuple(i for i in range(len(exp.layers)) if i not in exp.recurrent)
    sites = tuple(Site(layer, head) for layer in layers for head in range(config.num_key_value_heads))
    discovery, records = load_cases(exp, DISCOVERY, False, sites)
    print(f"Discovery eligible {len(discovery)}/{len(DISCOVERY)}", flush=True)
    result = {"checkpoint": args.checkpoint.name, "torch": str(torch.__version__), "device": args.device,
              "tokenizer_sha256": hashlib.sha256((args.checkpoint / "tokenizer.json").read_bytes()).hexdigest(),
              "query_heads": config.num_attention_heads, "kv_heads": config.num_key_value_heads,
              "head_width": config.head_dim, "discovery": records}
    if len(discovery) < 2:
        return {**result, "outcome": "insufficient_clean_discovery_controls"}
    width = config.head_dim
    if args.frozen_receipt:
        raw = args.frozen_receipt.read_bytes()
        prior = json.loads(raw)
        normalized = json.loads(json.dumps(result, allow_nan=False))
        if prior.get("outcome") != "measured" or any(prior.get(key) != val for key, val in normalized.items()):
            raise ValueError("Frozen receipt does not match this checkpoint, runtime, and discovery set.")
        selected = tuple(Site(row["layer"], row["head"], row["region"], tuple(row["fields"]))
                         for row in prior["selected"])
        prior["frozen_receipt_sha256"] = hashlib.sha256(raw).hexdigest()
        if args.prune_records:
            prior["selected_before_pruning"] = prior["selected"]
            selected, prior["pruning"] = prune_records(exp, discovery, selected, args.batch)
            prior["selected"] = [vars(site) for site in selected]
            prior["selected_scalars"] = edit_cost(selected, discovery[0][0][-1], width)
        return evaluate_frozen(exp, args, prior, sites, layers, discovery, selected, width, config.num_attention_heads)

    groups = [(site,) for site in sites] + [tuple(site for site in sites if site.layer == layer) for layer in layers]
    complements = [tuple(site for site in sites if site not in group) for group in groups]
    local = [[] for _ in groups + complements]
    for case, recipient, donor, _ in discovery:
        for bucket, row in zip(local, evaluate(exp, recipient, donor, groups + complements, case, args.batch), strict=True):
            bucket.append(row)
    result["localization"] = [{"sites": [vars(site) for site in group], "sufficiency": summary(rows),
                               "remaining_after_removal": summary(removal)}
                              for group, rows, removal in zip(groups, local[:len(groups)], local[len(groups):], strict=True)]
    ranking = sorted(sites, key=lambda site: (summary(local[sites.index(site)])["hits"],
                                              summary(local[sites.index(site)])["mean_margin"]), reverse=True)
    grid = candidate_grid(sites, ranking)
    spans = discovery[0][0][-1]
    grid.sort(key=lambda edit: edit_cost(edit, spans, width))
    measurements = [[] for _ in grid]
    for case, recipient, donor, receipt in discovery:
        for bucket, row in zip(measurements, evaluate(exp, recipient, donor, grid, case, args.batch), strict=True):
            bucket.append(row)
        print("Screened", receipt["subject"], flush=True)
    result["candidate_grid"] = [{"sites": [vars(site) for site in edit], "scalars": edit_cost(edit, spans, width),
                                 **summary(rows)} for edit, rows in zip(grid, measurements, strict=True)]
    selected = None
    for edit, rows in zip(grid, measurements, strict=True):
        if not all(row["new"]["exact"] for row in rows):
            continue
        protected = [evaluate(exp, recipient, donor, [edit], case, 1, (0, 1, 2))[0]
                     for case, recipient, donor, _ in discovery]
        if all(all(readout["exact"] for readout in row.values()) for row in protected):
            selected = edit
            result["selected_discovery_checks"] = protected
            break
    if selected is None:
        return {**result, "outcome": "no_joint_discovery_edit"}
    result["selected"] = [vars(site) for site in selected]
    result["selected_scalars"] = edit_cost(selected, spans, width)
    return evaluate_frozen(exp, args, result, sites, layers, discovery, selected, width, config.num_attention_heads)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--trace-readers", action="store_true")
    parser.add_argument("--later-distractor", action="store_true")
    parser.add_argument("--frozen-receipt", type=Path, help="Reuse a previously selected edit without searching again.")
    parser.add_argument("--prune-records", action="store_true", help="Try sub-edits on the discovery set only.")
    parser.add_argument("--audit-record-masks", action="store_true", help="Compare frozen footprint submasks.")
    args = parser.parse_args()
    if args.batch < 2:
        parser.error("--batch must be at least 2")
    if (args.prune_records or args.audit_record_masks) and not args.frozen_receipt:
        parser.error("Record-mask modes need a frozen discovery receipt")
    if args.prune_records and args.audit_record_masks:
        parser.error("Use record pruning or the submask audit in a given run")
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf-8")
