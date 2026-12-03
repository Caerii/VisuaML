"""Measure prospective transfer selection with native verification and charged work."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
import transformers

from bench_qwen2b_rank_writes import cache_matrix
from bench_qwen_crossed_answer import condition, greedy_reads, paired_alignment, patch, token_margins
from bench_qwen_recall_evaluation import timed
from qualify_local_archive_transfer import CausalLM
from qualify_qwen_recall_wordings import CANDIDATES
from qualify_stable_archive_tail import stable_condition
from qwen_attention_code_edit import ARCHIVE, NOTEBOOK
from trace_qwen_memory_edit import Experiment


CASES = (
    ("Finland", "white cup", "blue stone", "red lantern"),
    ("Angola", "green glove", "silver bell", "brown leaf"),
    ("Belgium", "pink lamp", "gold coin", "white hat"),
    ("Cyprus", "black spoon", "orange bottle", "blue scarf"),
    ("Ecuador", "yellow bowl", "red apple", "green hat"),
    ("Georgia", "brown chair", "pink ribbon", "gray cup"),
    ("Kenya", "silver fork", "black book", "orange mug"),
    ("Nepal", "red cup", "white shell", "purple kite"),
    ("Norway", "blue coat", "green key", "yellow bell"),
    ("Romania", "white glove", "black lamp", "pink coat"),
    ("Serbia", "orange key", "gray bowl", "gold leaf"),
    ("Tunisia", "black hat", "silver spoon", "blue plate"),
)
RETENTION_GATE = .80
PROBE_DOSE = .50
SAFETY_MARGIN = .125


def all_exact(reads):
    return all(item["exact"] for item in reads.values())


def split_modes(case):
    return tuple(dict(case, cues={key: cue for key, cue in case["cues"].items()
                                  if key.startswith("audit_") == audit}) for audit in (False, True))


def controls(exp, fixture):
    if fixture is None:
        return {"excluded": "prefix or cue alignment"}, None, 0.
    caches, prefill = timed(exp.device, lambda: tuple(exp.prefill(ids) for ids in fixture["prefixes"]))
    reads, seconds = timed(exp.device, lambda: {
        name: greedy_reads(exp, cache, fixture, fixture[answer])
        for name, cache, answer in zip(("old", "corrected"), caches, ("old", "new"), strict=True)
    })
    return dict(reads, eligible=all(all_exact(item) for item in reads.values()),
                prefill_seconds=prefill, read_seconds=seconds), caches, prefill


def basis(caches, layers, window):
    raw = cache_matrix(caches[0], layers, window).cpu().double()
    delta = (cache_matrix(caches[1], layers, window).cpu().double() - raw).flatten(1)
    left, singular, right = torch.linalg.svd(delta, full_matrices=False)
    radius = float(singular[:2].norm())
    if not radius:
        raise RuntimeError("Zero rank-two donor difference.")
    direction = torch.diag(singular[:2]) / radius
    return raw, left[:, :2], right[:2], direction, radius


def stage_verify(exp, cache_for, case):
    native, audit = split_modes(case)
    primary, primary_cost = timed(exp.device, lambda: greedy_reads(exp, cache_for(), native, case["new"]))
    alternate, alternate_cost = ({}, 0.)
    if all_exact(primary):
        alternate, alternate_cost = timed(exp.device, lambda: greedy_reads(exp, cache_for(), audit, case["new"]))
    return {"exact": bool(alternate) and all_exact(alternate), "native": primary, "audit": alternate,
            "seconds": primary_cost + alternate_cost, "canonical_seconds": primary_cost}


def run_pair(exp, layers, distinct, caches, prefill, reverse):
    window = distinct["window"]
    own, own_basis_cost = timed(exp.device, lambda: basis(caches[1], layers, window))
    source, source_basis_cost = timed(exp.device, lambda: basis(caches[0], layers, window))
    original, own_left, own_right, own_direction, radius = own
    _, source_left, source_right, source_direction, _ = source
    retention, geometry_cost = timed(exp.device, lambda: float(
        (own_left.T @ source_left @ source_direction @ source_right @ own_right.T).norm()
    ))
    matrices = {"own": radius * (own_left @ own_direction @ own_right),
                "direct": radius * (source_left @ source_direction @ source_right)}

    def patch_at(matrices):
        return patch(exp, caches[1][0], original, layers, window, matrices)

    def measure_probe():
        cache = patch_at([torch.zeros_like(matrices["direct"]), PROBE_DOSE * matrices["direct"]])
        return np.concatenate([token_margins(exp, cache, distinct["cues"][name], answer, 2)
                               for name, answer in zip(("target", "archive"), distinct["new"], strict=True)], axis=1)

    measured, response_cost = timed(exp.device, measure_probe)
    prediction = measured[0] + (measured[1] - measured[0]) / PROBE_DOSE
    # Freeze all ordering decisions before any full-dose outputs are read.
    choices = {"own_first": "own", "direct_first": "direct",
               "geometry_first": "direct" if retention >= RETENTION_GATE else "own",
               "response_first": "direct" if np.min(prediction) >= SAFETY_MARGIN else "own"}
    order = ("direct", "own") if reverse else ("own", "direct")
    audit = {name: stage_verify(exp, lambda: patch_at([matrices[name]]), distinct) for name in order}
    costs = {"own_setup": prefill[1] + own_basis_cost, "source_setup": prefill[0] + source_basis_cost,
             "geometry": geometry_cost, "response": response_cost}
    return {"retention": retention, "half_dose_margins": measured.tolist(), "predicted_margins": prediction.tolist(),
            "choices": choices, "audit": audit, "costs": costs, "norm_cap": radius}


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    if args.full_attention:
        exp = CausalLM(args.checkpoint)
        exp.device = torch.device(args.device)
        exp.model.to(exp.device)
        layers = list(range(exp.model.config.num_hidden_layers))
        prepare = stable_condition
    else:
        exp = Experiment(args.checkpoint, args.device)
        layers = [index for index, kind in enumerate(exp.model.config.text_config.layer_types)
                  if kind == "full_attention"]
        prepare = condition
    target, archive = CANDIDATES["question_and_field"]
    wordings = {"target": NOTEBOOK, "archive": ARCHIVE, "audit_target": target, "audit_archive": archive}
    results = []
    for index, (entity, old, new, independent) in enumerate(CASES):
        fixtures = [prepare(exp, wordings, entity, old, new, code) for code in (old, independent)]
        checks, caches, prefill = zip(*(controls(exp, fixture) for fixture in fixtures), strict=True)
        row = dict(entity=entity, old=old, new=new, archive=independent, controls=checks)
        if paired_alignment(fixtures) and all(item.get("eligible", False) for item in checks):
            row["measurement"] = run_pair(exp, layers, fixtures[1], caches, prefill, bool(index % 2))
        results.append(row)
        print(entity, [item.get("eligible", False) for item in checks], "paired" if "measurement" in row else "", flush=True)
    return {"checkpoint": args.checkpoint.name, "tokenizer_sha256": sha256(
                (args.checkpoint / "tokenizer.json").read_bytes()).hexdigest(),
            "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(), "device": str(exp.device),
            "full_attention": args.full_attention, "torch": torch.__version__, "transformers": transformers.__version__,
            "wordings": wordings, "retention_gate": RETENTION_GATE, "probe_dose": PROBE_DOSE,
            "safety_margin": SAFETY_MARGIN, "results": results}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--full-attention", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n")
