"""Separate shared answer identity from the choice of first-token rivals."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
import transformers

import _visuaml_source  # noqa: F401
from bench_qwen2b_rank_writes import cache_matrix
from bench_qwen2b_shared_write_basis import DISTRACTOR, TEST_CASES
from bench_qwen_recall_evaluation import timed
from bench_qwen_response_rank import PROBE_STEP, patch
from qwen_attention_code_edit import ARCHIVE, NOTEBOOK, generate_batch, generate_from_output, prepare
from trace_qwen_memory_edit import Experiment
from visuaml.fast_weights import linear_guard_limit


ARCHIVE_CODES = ("silver key", "purple scarf", "orange mug", "yellow rope",
                 "black feather", "white gloves", "red ribbon", "green lamp")
ARCHIVE_FLOOR = .5


def rival_from_logits(logits, gold):
    return next(token for token in logits.topk(2).indices.tolist() if token != gold)


def assess(exp, cache, cues, expected, *, target_rival_gold=None):
    reads = {}
    for name, cue in cues.items():
        if name in ("target", "archive"):
            out = exp.replay(cue, exp.repeat_cache(cache, 1), 1)
            gold = target_rival_gold if name == "target" and target_rival_gold is not None else expected[name][0]
            rival = rival_from_logits(out.logits[0, -1], gold)
            reads[name] = dict(generate_from_output(exp, out, expected[name])[0], strongest_rival=rival)
        else:
            reads[name] = generate_batch(exp, cue, exp.repeat_cache(cache, 1), expected[name], 1)[0]
    return reads


def reading_geometry(logits, gold, rivals):
    # Only the selected vocabulary columns cross the device boundary.
    pairs = logits[:, [gold, *rivals]].double().cpu().numpy()
    margins = pairs[:, :1] - pairs[:, 1:]
    rows = ((margins[1:5] - margins[5:]) / (2 * PROBE_STEP)).T
    return margins[0], rows


def measure_condition(exp, layers, wordings, entity, old, new, archive):
    result = {"archive": archive}
    case = prepare(exp, entity, old, new, DISTRACTOR, archive=archive)
    if case is None:
        return dict(result, excluded="prefix alignment")
    texts, prefixes, (old_ids, new_ids), _, _, spans = case
    archive_ids = exp.ids(" " + archive)
    cues = {name: exp.ids(wording) for name, wording in wordings.items()}
    if (len(archive_ids) != 2 or new_ids[0] in (old_ids[0], archive_ids[0])
            or (archive != old and old_ids[0] == archive_ids[0])
            or any(exp.ids(text + wordings[name]) != ids + cue
                   for text, ids in zip(texts, prefixes, strict=True) for name, cue in cues.items())):
        return dict(result, excluded="answer or cue alignment")
    (base, donor), prefill_time = timed(exp.device, lambda: tuple(exp.prefill(ids) for ids in prefixes))
    original_answers = {"target": old_ids, "archive": archive_ids,
                        "audit_target": old_ids, "audit_archive": archive_ids}
    new_answers = dict(original_answers, target=new_ids, audit_target=new_ids)
    original = assess(exp, base, cues, original_answers, target_rival_gold=new_ids[0])
    corrected = assess(exp, donor, cues, new_answers)

    window = slice(spans["code"].start, spans["distractor"].start)
    raw = cache_matrix(base, layers, window).cpu().double()
    delta = (cache_matrix(donor, layers, window).cpu().double() - raw).flatten(1)
    left, singular, right = torch.linalg.svd(delta, full_matrices=False)
    radius = float(singular[:2].norm())
    if not radius:
        return dict(result, excluded="zero donor difference")

    def write(coefficients):
        matrix = torch.as_tensor(coefficients).reshape(2, 2).to(left)
        return radius * (left[:, :2] @ matrix @ right[:2])

    outcomes = {"old": original, "corrected": corrected}
    rivals = {
        "fixed": (old_ids[0], new_ids[0]),
        "frozen": (original["target"]["strongest_rival"], original["archive"]["strongest_rival"]),
    }

    def sense():
        offsets = PROBE_STEP * np.eye(4)
        coordinates = np.concatenate((np.zeros((1, 4)), offsets, -offsets))
        cache = patch(exp, base, raw, layers, window, [write(x) for x in coordinates])
        columns = tuple(zip(*rivals.values(), strict=True))
        return tuple(reading_geometry(
            exp.replay(cues[name], exp.repeat_cache(cache, 1), len(coordinates)).logits[:, -1],
            new_answers[name][0], columns[index],
        ) for index, name in enumerate(("target", "archive")))

    ((target_origin, targets), (guard_origin, guards)), sense_time = timed(exp.device, sense)
    reconstruction = (torch.diag(singular[:2]) / radius).flatten().numpy()
    writes = {"reconstruction": reconstruction}
    geometry = {}
    for index, name in enumerate(rivals):
        target, guard = targets[index], guards[index]
        target_norm, guard_norm = np.linalg.norm(target), np.linalg.norm(guard)
        null_gain, _ = linear_guard_limit(target, guard, radius=1.)
        # On eligible controls leave a half-logit buffer against the
        # selected opponent. A guard increase is always allowed.
        slack = max(0., guard_origin[index] - ARCHIVE_FLOOR)
        if target @ guard < 0:
            gain, coefficients = linear_guard_limit(target, guard, radius=1., guard_tolerance=slack)
        else:
            gain, coefficients = target_norm, target / target_norm if target_norm else target
        writes[name] = coefficients
        geometry[name] = {
            "rivals": rivals[name], "baseline_target_pair": float(target_origin[index]),
            "baseline_archive_pair": float(guard_origin[index]), "target": target.tolist(),
            "archive": guard.tolist(),
            "cosine": float(target @ guard / (target_norm * guard_norm)) if target_norm and guard_norm else None,
            "null_gain_fraction": null_gain / target_norm if target_norm else None,
            "allowed_archive_drop": float(slack), "best_target_gain": float(gain),
            "predicted_target_pair": float(target_origin[index] + gain),
            "predicted_archive_pair": float(guard_origin[index] + guard @ coefficients),
        }

    verify_times = {}
    for name, coefficients in writes.items():
        outcomes[name], verify_times[name] = timed(exp.device, lambda: assess(
            exp, patch(exp, base, raw, layers, window, [write(coefficients)]), cues, new_answers
        ))
    return dict(result, answers=new_answers, original_answers=original_answers, geometry=geometry,
                radius=radius, write_norms={name: float(write(x).norm()) for name, x in writes.items()},
                outcomes=outcomes, seconds={"prefill": prefill_time, "sense": sense_time, "verify": verify_times})


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    exp = Experiment(args.checkpoint, args.device)
    layers = [i for i, kind in enumerate(exp.model.config.text_config.layer_types) if kind == "full_attention"]
    tokenizer = sha256((args.checkpoint / "tokenizer.json").read_bytes()).hexdigest()
    qualification = args.qualification.read_bytes()
    prior = json.loads(qualification)
    if (not prior["qualified"] or (prior["checkpoint"], prior["tokenizer_sha256"]) !=
            (args.checkpoint.name, tokenizer)):
        raise ValueError("A matching qualified wording receipt is required.")
    extra_target, extra_archive = prior["families"][prior["selected"]]
    wordings = {"target": NOTEBOOK, "archive": ARCHIVE,
                "audit_target": extra_target, "audit_archive": extra_archive}
    rows = []
    for index, ((entity, old, new), independent) in enumerate(zip(TEST_CASES, ARCHIVE_CODES, strict=True)):
        archives = {"shared": old, "distinct": independent}
        order = ("distinct", "shared") if index % 2 else ("shared", "distinct")
        conditions = {name: measure_condition(exp, layers, wordings, entity, old, new, archives[name])
                      for name in order}
        rows.append(dict(entity=entity, old=old, new=new, conditions=conditions))
        print(entity, flush=True)
    return {"checkpoint": args.checkpoint.name, "tokenizer_sha256": tokenizer,
            "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "readout_sha256": sha256(Path(__file__).with_name("qwen_attention_code_edit.py").read_bytes()).hexdigest(),
            "qualification_sha256": sha256(qualification).hexdigest(),
            "torch": torch.__version__, "transformers": transformers.__version__, "device": str(exp.device),
            "layers": layers, "rank": 2, "probe_step": PROBE_STEP, "archive_floor": ARCHIVE_FLOOR,
            "wordings": wordings, "distractor": DISTRACTOR, "results": rows}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("checkpoint", "qualification", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8")
