"""Measure whether cheap recall probes are worth the native checks they save."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import torch

from bench_qwen2b_selective_matrix_write import TEST_CASES, TEST_DISTRACTOR, apply_plans, candidate_plans
from bench_qwen2b_trace_propagation import ATT_FIELDS, REC_FIELDS
from bench_qwen_position_template_shift import shifted_prepare
from bench_qwen_recall_evaluation import timed
from bench_qwen_recall_fresh import matched_queries
from qwen_attention_code_edit import NOTEBOOK, generate_batch
from qwen_probe_batch import serial_probes
from trace_qwen_memory_edit import Experiment


GROUPS = ("all_layers", "selected_layers", "other_layers")


def make_groups(exp):
    plans = candidate_plans(exp.recurrent)
    all_layers = plans["all_matrices"][1]
    selected_layers = plans["early_late"][1]
    return {
        "all_layers": {"old": plans["old"], "all": plans["all_matrices"],
                       "all_half": (True, all_layers, .5), "all_quarter": (True, all_layers, .25)},
        "selected_layers": {"old": plans["old"], "selected": plans["early_late"],
                            "selected_half": (True, selected_layers, .5),
                            "selected_quarter": (True, selected_layers, .25)},
        "other_layers": {"old": plans["old"], "attention": plans["attention"],
                         "middle": plans["middle"], "late": plans["late"]},
    }


def concatenate(exp, caches):
    combined = exp.repeat_cache(caches[0], 1)
    for index, layer in enumerate(combined.layers):
        for name in (*ATT_FIELDS, *REC_FIELDS):
            if getattr(layer, name, None) is not None:
                setattr(layer, name, torch.cat([getattr(cache.layers[index], name) for cache in caches]))
    return combined


def first_token(exp, query, expected, cache, count):
    return [row["first_margin"] for row in generate_batch(
        exp, query, exp.repeat_cache(cache, 1), expected[:1], count
    )]


def passing(reads, names):
    accepted = []
    for row, name in enumerate(names):
        if row == 0:
            continue
        if all(reads[probe][row]["exact"] for probe in ("completion", "question")) and all(
            not reads[guard][0]["exact"] or reads[guard][row]["exact"] for guard in ("archive", "country")
        ):
            accepted.append(name)
    return accepted


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    raw = args.prior.read_bytes()
    prior = json.loads(raw)
    tokenizer = sha256((args.checkpoint / "tokenizer.json").read_bytes()).hexdigest()
    if (args.checkpoint.name, tokenizer) != (prior["checkpoint"], prior["tokenizer_sha256"]):
        raise ValueError("Checkpoint differs from the reference selection.")
    exp = Experiment(args.checkpoint, args.device)
    groups = make_groups(exp)
    attention = [i for i, kind in enumerate(exp.model.config.text_config.layer_types) if kind == "full_attention"]
    queries = {name: exp.ids(text) for name, text in matched_queries(exp).items()}
    rows = []
    for entity, previous, updated in TEST_CASES:
        case = shifted_prepare(exp, entity, previous, updated, TEST_DISTRACTOR)
        if case is None:
            raise RuntimeError(f"Unaligned holdout case: {entity}")
        _, prefixes, (old, new), country, (_, archive, country_q), spans = case
        cut = spans["code"].stop
        suffix = prefixes[0][cut:]
        if suffix != prefixes[1][cut:]:
            raise RuntimeError("Two prefixes have different post-code tokens.")
        (base, donor), common_seconds = timed(
            exp.device, lambda: tuple(exp.prefill(prefix[:cut]) for prefix in prefixes)
        )
        rotation = len(rows) % len(GROUPS)
        schedule = GROUPS[rotation:] + GROUPS[:rotation]
        prepared = {name: timed(exp.device, lambda: exp.replay(
            suffix, apply_plans(exp, base, donor, attention, groups[name]), 4
        ).past_key_values) for name in schedule}
        caches = {name: item[0] for name, item in prepared.items()}
        batch_order = tuple(GROUPS)

        screen_cache, merge_seconds = timed(exp.device, lambda: concatenate(exp, [caches[name] for name in batch_order]))
        target, target_seconds = timed(exp.device, lambda: first_token(exp, exp.ids(NOTEBOOK), new, screen_cache, 12))
        protection, guard_seconds = timed(exp.device, lambda: first_token(exp, archive, old, screen_cache, 12))
        screening_seconds = merge_seconds + target_seconds + guard_seconds
        scores, target_only = {}, {}
        for j, name in enumerate(batch_order):
            offsets = range(4 * j + 1, 4 * j + 4)
            target_only[name] = max(target[i] for i in offsets)
            scores[name] = max(target[i] + 2 * min(0., protection[i]) for i in offsets)
        ranked = sorted(batch_order, key=scores.__getitem__, reverse=True)

        def halve():
            batch = concatenate(exp, [caches[name] for name in ranked[:2]])
            return first_token(exp, queries["question"], new, batch, 8)

        rung, halving_seconds = timed(exp.device, halve)
        surviving_group = max(range(2), key=lambda j: max(rung[4 * j + 1:4 * j + 4]))
        choices = {"fixed": "all_layers", "target_only": max(target_only, key=target_only.__getitem__),
                   "guard_screen": ranked[0], "halving": ranked[surviving_group]}

        # Audit all lanes after the policy decisions have been frozen.
        probes = (("question", queries["question"], new), ("completion", queries["completion"], new),
                  ("archive", archive, old), ("country", country_q, country))
        audit = {name: timed(exp.device, lambda: serial_probes(exp, caches[name], probes, 4))
                 for name in schedule}
        passed = {name: passing(audit[name][0], tuple(groups[name])) for name in GROUPS}
        setup_all = sum(item[1] for item in prepared.values())
        policies = {}
        for policy, name in choices.items():
            preparation = prepared[name][1] if policy == "fixed" else setup_all
            screening = 0. if policy == "fixed" else screening_seconds
            if policy == "target_only":
                screening -= guard_seconds
            if policy == "halving":
                screening += halving_seconds
            policies[policy] = {"selected_group": name, "passed": passed[name],
                                "seconds": common_seconds + preparation + screening + audit[name][1]}
        visited = GROUPS[:1] if passed[GROUPS[0]] else GROUPS[:2]
        policies["fixed_with_fallback"] = {
            "selected_group": visited[-1], "passed": passed[visited[-1]],
            "seconds": common_seconds + sum(prepared[name][1] + audit[name][1] for name in visited),
        }
        rows.append({"entity": entity, "short_guard_scores": scores, "short_target_scores": target_only,
                     "screening_seconds": screening_seconds, "target_screening_seconds": merge_seconds + target_seconds,
                     "halving_seconds": halving_seconds,
                     "common_prefill_seconds": common_seconds,
                     "preparation_seconds": {name: item[1] for name, item in prepared.items()},
                     "audit_seconds": {name: item[1] for name, item in audit.items()},
                     "audit_passes": passed, "policies": policies})
        print(entity, flush=True)
    return {"checkpoint": args.checkpoint.name, "tokenizer_sha256": tokenizer,
            "prior_sha256": sha256(raw).hexdigest(),
            "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "torch": torch.__version__, "device": args.device, "groups": groups, "results": rows}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("checkpoint", "prior", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8")
