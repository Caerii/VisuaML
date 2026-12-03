"""Select recurrent layer writes on one cohort and evaluate on another."""

from argparse import ArgumentParser
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import torch
import transformers

from bench_qwen2b_rank_writes import CASES as TEST_CASES
from bench_qwen2b_shared_write_basis import DISTRACTOR as TRAIN_DISTRACTOR, TEST_CASES as TRAIN_CASES
from bench_qwen2b_trace_propagation import ATT_FIELDS
from bench_qwen_position_template_shift import shifted_prepare
from bench_qwen_recall_fresh import matched_queries
from qwen_attention_code_edit import generate_batch, prepare
from trace_qwen_memory_edit import Experiment


TEST_DISTRACTOR = "\nThe lantern went out. A truck drove past the empty market."
GUARDS = ("archive", "country")


def candidate_plans(layers):
    band_size = len(layers) // 3
    if band_size * 3 != len(layers):
        raise ValueError("Expected three equal recurrent bands.")
    bands = {name: tuple(layers[i * band_size:(i + 1) * band_size])
             for i, name in enumerate(("early", "middle", "late"))}
    plans = {"old": (False, (), 0.), "attention": (True, (), 0.),
             "all_matrices": (True, tuple(layers), 1.)}
    for size in (1, 2):
        for group in combinations(bands, size):
            plans["_".join(group)] = (True, tuple(i for name in group for i in bands[name]), 1.)
    plans["all_half"] = (True, tuple(layers), .5)
    return plans


def apply_plans(exp, base, donor, attention_layers, plans):
    batch = exp.repeat_cache(base, len(plans))
    for row, (attention, recurrent, dose) in enumerate(plans.values()):
        if attention:
            for layer in attention_layers:
                for field in ATT_FIELDS:
                    getattr(batch.layers[layer], field)[row].copy_(getattr(donor.layers[layer], field)[0])
        for layer in recurrent:
            dest = batch.layers[layer].recurrent_states[row]
            source = donor.layers[layer].recurrent_states[0]
            if dose == 1.:
                dest.copy_(source)
            else:
                dest.lerp_(source, dose)
    return batch


def evaluate(exp, attention_layers, wordings, plans, cases, distractor, prepare_case, *, prefix_cache=None):
    queries = {name: exp.ids(text) for name, text in wordings.items()}
    rows = []
    for entity, previous, updated in cases:
        case = prepare_case(exp, entity, previous, updated, distractor)
        if case is None:
            rows.append({"entity": entity, "excluded": "cache token alignment"})
            continue
        texts, prefixes, (old, target), country, (_, archive, country_q), spans = case
        if any(exp.ids(text + wording) != prefix + queries[name]
               for text, prefix in zip(texts, prefixes, strict=True)
               for name, wording in wordings.items()):
            rows.append({"entity": entity, "excluded": "query token alignment"})
            continue
        cut = spans["code"].stop
        suffix = prefixes[0][cut:]
        if suffix != prefixes[1][cut:]:
            raise RuntimeError("Post-code tokens differ between donor and old prefixes.")
        key = tuple(tuple(prefix[:cut]) for prefix in prefixes)
        if prefix_cache is None:
            base, donor = (exp.prefill(prefix) for prefix in key)
        else:
            if key not in prefix_cache:
                prefix_cache[key] = tuple(exp.prefill(prefix) for prefix in key)
            base, donor = prefix_cache[key]
        batch = apply_plans(exp, base, donor, attention_layers, plans)
        batch = exp.replay(suffix, batch, len(plans)).past_key_values
        outputs = {name: {} for name in plans}
        for probe, query, answer in (
            ("completion", queries["completion"], target), ("question", queries["question"], target),
            ("archive", archive, old), ("country", country_q, country),
        ):
            reads = generate_batch(exp, query, exp.repeat_cache(batch, 1), answer, len(plans))
            for name, read in zip(plans, reads, strict=True):
                outputs[name][probe] = read
        rows.append({"entity": entity, "outputs": outputs})
        print(entity, flush=True)
    return rows


def policy_score(rows, name):
    joint = safe_answers = lost = 0
    for row in rows:
        if "outputs" not in row:
            continue
        old, changed = row["outputs"]["old"], row["outputs"][name]
        harm = sum(old[guard]["exact"] and not changed[guard]["exact"] for guard in GUARDS)
        answers = sum(changed[probe]["exact"] for probe in ("completion", "question"))
        joint += answers == 2 and harm == 0
        safe_answers += answers if harm == 0 else 0
        lost += harm
    return {"joint": joint, "safe_answers": safe_answers, "guards_lost": lost}


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    raw = args.prior.read_bytes()
    prior = json.loads(raw)
    tokenizer = sha256((args.checkpoint / "tokenizer.json").read_bytes()).hexdigest()
    if (args.checkpoint.name, tokenizer) != (prior["checkpoint"], prior["tokenizer_sha256"]):
        raise ValueError("Checkpoint differs from prior trace localization.")
    exp = Experiment(args.checkpoint, args.device)
    plans = candidate_plans(exp.recurrent)
    wordings = matched_queries(exp)
    train = evaluate(exp, prior["attention_layers"], wordings, plans, TRAIN_CASES, TRAIN_DISTRACTOR, prepare)
    train_scores = {name: policy_score(train, name) for name in plans if name != "old"}
    selected = max(train_scores, key=lambda name: (
        train_scores[name]["joint"], train_scores[name]["safe_answers"],
        -train_scores[name]["guards_lost"], -len(plans[name][1]), -plans[name][2],
    ))
    print(f"Frozen training winner: {selected}", flush=True)
    keep = dict.fromkeys(("old", "attention", "all_matrices", selected))
    # Keep the batch shape and row positions fixed without testing unused policies.
    heldout_plans = {name if name in keep else f"padding_{index}": plan if name in keep else plans["old"]
                     for index, (name, plan) in enumerate(plans.items())}
    test = evaluate(exp, prior["attention_layers"], wordings, heldout_plans, TEST_CASES,
                    TEST_DISTRACTOR, shifted_prepare)
    for row in test:
        if "outputs" in row:
            row["outputs"] = {name: row["outputs"][name] for name in keep}
    return {"checkpoint": args.checkpoint.name, "tokenizer_sha256": tokenizer,
            "prior_sha256": sha256(raw).hexdigest(),
            "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "torch": torch.__version__, "transformers": transformers.__version__, "device": args.device,
            "plans": plans, "training_scores": train_scores, "selected": selected,
            "heldout_plans": heldout_plans,
            "heldout_scores": {name: policy_score(test, name) for name in keep},
            "train_distractor": TRAIN_DISTRACTOR, "test_distractor": TEST_DISTRACTOR,
            "train": train, "test": test}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("checkpoint", "prior", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8")
