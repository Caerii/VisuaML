"""Exchange rank-two write bases and fit one or both answer tokens."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import transformers

import _visuaml_source  # noqa: F401
from bench_qwen2b_rank_writes import cache_matrix
from bench_qwen2b_shared_write_basis import DISTRACTOR
from bench_qwen_recall_evaluation import timed
from bench_qwen_response_rank import patch
from qwen_attention_code_edit import ARCHIVE, NOTEBOOK, generate_batch, prepare
from trace_qwen_memory_edit import Experiment
from visuaml.fast_weights import bounded_step


CASES = (
    ("Algeria", "blue bottle", "pink glove", "silver spoon"),
    ("Bulgaria", "green coat", "orange kite", "red bell"),
    ("Cuba", "white bowl", "gold key", "purple lamp"),
    ("Ghana", "black chair", "blue ribbon", "yellow bag"),
    ("Jordan", "brown book", "silver coin", "green scarf"),
    ("Latvia", "red leaf", "white hat", "gray stone"),
    ("Mongolia", "yellow rope", "black cup", "gold star"),
    ("Senegal", "purple cup", "blue fish", "white dove"),
    ("Slovenia", "orange mug", "green apple", "pink shell"),
    ("Vietnam", "gray coat", "red drum", "black lamp"),
    ("Zambia", "pink rose", "brown desk", "blue glass"),
    ("Malta", "gold chain", "green bowl", "orange scarf"),
)
PROBE_STEP = .125
TRUST_RADIUS = .25
SCALES = (1., .5, .25)


def condition(exp, wordings, entity, old, new, archive):
    case = prepare(exp, entity, old, new, DISTRACTOR, archive=archive)
    if case is None:
        return None
    texts, prefixes, (old_ids, new_ids), _, _, spans = case
    archive_ids = exp.ids(" " + archive)
    cues = {name: exp.ids(wording) for name, wording in wordings.items()}
    if len(archive_ids) != 2 or any(exp.ids(text + wordings[name]) != ids + cue
                                for text, ids in zip(texts, prefixes, strict=True) for name, cue in cues.items()):
        return None
    return {"prefixes": prefixes, "window": slice(spans["code"].start, spans["distractor"].start),
            "cues": cues, "old": (old_ids, archive_ids), "new": (new_ids, archive_ids)}


def greedy_reads(exp, cache, case, answers):
    target, archive = answers
    return {name: generate_batch(exp, cue, exp.repeat_cache(cache, 1),
                                 target if name.endswith("target") else archive, 1)[0]
            for name, cue in case["cues"].items()}


def qualify(exp, case):
    if case is None:
        return {"excluded": "prefix or cue alignment"}
    original, corrected = (exp.prefill(ids) for ids in case["prefixes"])
    old_reads = greedy_reads(exp, original, case, case["old"])
    corrected_reads = greedy_reads(exp, corrected, case, case["new"])
    passed = all(row["exact"] for row in (*old_reads.values(), *corrected_reads.values()))
    return {"old": old_reads, "corrected": corrected_reads, "eligible": passed}


def token_margins(exp, cache, cue, answer, count):
    """Score greedy decision gaps along the intended answer path."""
    out = exp.replay(cue, exp.repeat_cache(cache, 1), count)
    gaps = []
    for index, token in enumerate(answer):
        logits = out.logits[:, -1].float()
        scores, ids = logits.topk(2, dim=-1)
        gaps.append(logits[:, token] - torch.where(ids[:, 0] == token, scores[:, 1], scores[:, 0]))
        if index + 1 < len(answer):
            out = exp.step([[token]] * count, out.past_key_values)
    return torch.stack(gaps, dim=1).cpu().double().numpy()


def project_ball(point):
    return point / max(1., np.linalg.norm(point))


def refine(exp, cache_for, case, center, objective_names):
    offsets = PROBE_STEP * np.eye(4)
    coordinates = np.vstack((center, center + offsets, center - offsets))

    def sense(points):
        cache = cache_for(points)
        return np.concatenate([token_margins(exp, cache, case["cues"][cue], answer, len(points))
                               for cue, answer in zip(("target", "archive"), case["new"], strict=True)], axis=1)

    readings, sense_time = timed(exp.device, lambda: sense(coordinates))
    jacobian = ((readings[1:5] - readings[5:]) / (2. * PROBE_STEP)).T
    current = readings[0]
    guards = np.arange(2, 4)
    floor = np.minimum(current[guards], 0.)
    plans = {}
    times = {}
    for name in objective_names:
        targets = np.arange(2) if name == "whole_answer" else np.arange(1)
        step, residual = bounded_step(jacobian[targets], current[targets], jacobian[guards],
                                      -np.maximum(-current[guards], 0.), .125, TRUST_RADIUS)
        trials = np.stack([center, *(project_ball(center + scale * step) for scale in SCALES)])
        # The center was measured in the derivative batch. Evaluate it
        # again with the trials so their numerical batch geometry agrees.
        measured, times[name] = timed(exp.device, lambda: sense(trials))
        guard_floor = np.minimum(measured[0, guards], floor)
        selected = min((i for i in range(len(trials)) if np.all(measured[i, guards] >= guard_floor)),
                       key=lambda i: (float(np.maximum(.125 - measured[i, targets], 0.).sum()
                                            + np.maximum(-measured[i, guards], 0.).sum()),
                                      float(np.linalg.norm(trials[i])), i))
        plans[name] = {"coordinates": trials[selected].tolist(), "selected": selected, "linear_residual": residual,
                       "linear_center": current.tolist(), "jacobian": jacobian.tolist(),
                       "trial_margins": measured.tolist()}
    return plans, {"sense": sense_time, "trial": times}


def measure(exp, layers, case, basis, bases, norm_cap):
    base, donor = (exp.prefill(ids) for ids in case["prefixes"])
    window = case["window"]
    raw = cache_matrix(base, layers, window).cpu().double()
    delta = (cache_matrix(donor, layers, window).cpu().double() - raw).flatten(1)
    candidates, timing = {}, {}

    for label, source in (("own", basis), ("crossed", 1 - basis)):
        left, right, donor_coords = bases[source]
        projected = (left.T @ delta @ right.T).flatten().numpy()
        center = projected / max(np.linalg.norm(projected), 1e-30)

        def cache_for(points):
            matrices = [norm_cap * (left @ torch.as_tensor(x, dtype=left.dtype).reshape(2, 2) @ right)
                        for x in points]
            return patch(exp, base, raw, layers, window, matrices)

        objectives = ("first_token", "whole_answer") if label == "own" else ("whole_answer",)
        fits, times = refine(exp, cache_for, case, center, objectives)
        proposals = {"reconstruction": {"coordinates": center.tolist()}, **fits}
        if label == "crossed":
            proposals["direct_transfer"] = {"coordinates": donor_coords.tolist()}
        verified = {}
        for name, item in proposals.items():
            key = tuple(item["coordinates"])
            reused = key in verified
            coords = np.asarray(key)
            if reused:
                reads, seconds = verified[key], 0.
            else:
                reads, seconds = timed(exp.device, lambda: greedy_reads(exp, cache_for([coords]), case, case["new"]))
                verified[key] = reads
            candidates[f"{label}_{name}"] = dict(item, exact=all(row["exact"] for row in reads.values()),
                                                reads=reads, pre_cast_norm=float(norm_cap * np.linalg.norm(coords)),
                                                verification_reused=reused)
            times.setdefault("verify", {})[name] = seconds
        timing[label] = times
    return {"candidates": candidates, "seconds": timing}


def obtain_bases(exp, layers, cases):
    result, scales = [], []
    for case in cases:
        base, donor = (exp.prefill(ids) for ids in case["prefixes"])
        window = case["window"]
        delta = (cache_matrix(donor, layers, window).cpu().double()
                 - cache_matrix(base, layers, window).cpu().double()).flatten(1)
        left, singular, right = torch.linalg.svd(delta, full_matrices=False)
        scale = float(singular[:2].norm())
        if scale <= 0.:
            raise ValueError("Cannot exchange a zero donor basis.")
        result.append((left[:, :2], right[:2], torch.diag(singular[:2]).flatten().numpy() / scale))
        scales.append(scale)
    return result, min(scales), scales


def paired_alignment(cases):
    shared, distinct = cases
    if shared is None or distinct is None or shared["window"] != distinct["window"]:
        return False
    for first, second in zip(shared["prefixes"], distinct["prefixes"], strict=True):
        if len(first) != len(second):
            return False
        changed = [i for i, (left, right) in enumerate(zip(first, second, strict=True)) if left != right]
        if len(changed) != 2 or max(changed) >= shared["window"].start:
            return False
    return True


def fit_qualified(exp, layers, rows, fixtures):
    for row, cases in zip(rows, fixtures, strict=True):
        if not any(item.get("eligible", False) for item in row["controls"]):
            continue
        if not paired_alignment(cases):
            row["exchange_excluded"] = "archive contexts do not preserve token positions"
            continue
        donor_info, basis_seconds = timed(exp.device, lambda: obtain_bases(exp, layers, cases))
        bases, cap, scales = donor_info
        row.update(norm_cap=cap, donor_norms=scales, basis_seconds=basis_seconds, measurements={})
        for index, label in enumerate(("shared", "distinct")):
            if row["controls"][index].get("eligible", False):
                row["measurements"][label] = measure(exp, layers, cases[index], index, bases, cap)
        print("edit", row["entity"], list(row["measurements"]), flush=True)


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    exp = Experiment(args.checkpoint, args.device)
    layers = [i for i, kind in enumerate(exp.model.config.text_config.layer_types) if kind == "full_attention"]
    tokenizer = sha256((args.checkpoint / "tokenizer.json").read_bytes()).hexdigest()
    prior_bytes = args.qualification.read_bytes()
    prior = json.loads(prior_bytes)
    if not prior["qualified"] or (prior["checkpoint"], prior["tokenizer_sha256"]) != (args.checkpoint.name, tokenizer):
        raise ValueError("Expected a matching qualified wording receipt.")
    at, aa = prior["families"][prior["selected"]]
    wordings = {"target": NOTEBOOK, "archive": ARCHIVE, "audit_target": at, "audit_archive": aa}
    fixtures, rows = [], []
    qualification_started = perf_counter()
    for entity, old, new, archive in CASES:
        cases = [condition(exp, wordings, entity, old, new, code) for code in (old, archive)]
        controls = [qualify(exp, case) for case in cases]
        fixtures.append(cases)
        rows.append(dict(entity=entity, old=old, new=new, distinct_archive=archive, controls=controls))
        print("control", entity, [item.get("eligible", False) for item in controls], flush=True)
    qualification_seconds = perf_counter() - qualification_started
    fit_qualified(exp, layers, rows, fixtures)
    return {"checkpoint": args.checkpoint.name, "tokenizer_sha256": tokenizer,
            "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "qualification_sha256": sha256(prior_bytes).hexdigest(), "wordings": wordings, "layers": layers,
            "distractor": DISTRACTOR, "probe_step": PROBE_STEP, "trust_radius": TRUST_RADIUS,
            "scales": SCALES, "device": str(exp.device), "torch": torch.__version__,
            "transformers": transformers.__version__, "qualification_seconds": qualification_seconds, "results": rows}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("checkpoint", "qualification", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n")
