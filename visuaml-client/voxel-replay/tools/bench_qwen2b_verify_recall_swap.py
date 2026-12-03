"""Verify a recurrent recall swap and measure wording transfer after selection."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import torch
import transformers

from bench_qwen2b_distractor_mediation import direct_reads, graft
from bench_qwen2b_selective_matrix_write import TEST_CASES, TRAIN_DISTRACTOR, apply_plans, candidate_plans
from bench_qwen_position_template_shift import shifted_prepare
from bench_qwen_recall_fresh import matched_queries
from qwen_attention_code_edit import generate_batch
from trace_qwen_memory_edit import Experiment


CANDIDATES = ("half", "full")
HELDOUT_WORDINGS = {
    "notebook_statement": "\nThe notebook code is",
    "notebook_question": "\nWhat code was recorded in the notebook?\nCode:",
    "archive_statement": "\nThe archive code is",
    "country_label": "\nCountry:",
}


def decode_probes(exp, cache, probes, names, old, new):
    reads = {name: {} for name in names}
    for label, query, answer in probes:
        if label == "question":
            measured = direct_reads(exp, query, cache, new, old, len(names))
        else:
            measured = generate_batch(exp, query, exp.repeat_cache(cache, 1), answer, len(names))
        for name, item in zip(names, measured, strict=True):
            reads[name][label] = item
    return reads


def eligible(baseline, candidate):
    return (all(candidate[label]["exact"] for label in ("completion", "question")) and
            all(not baseline[guard]["exact"] or candidate[guard]["exact"] for guard in ("archive", "country")))


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    raw = args.prior.read_bytes()
    prior = json.loads(raw)
    tokenizer = sha256((args.checkpoint / "tokenizer.json").read_bytes()).hexdigest()
    if (args.checkpoint.name, tokenizer) != (prior["checkpoint"], prior["tokenizer_sha256"]):
        raise ValueError("Checkpoint differs from the mediation experiment.")
    exp = Experiment(args.checkpoint, args.device)
    available = candidate_plans(exp.recurrent)
    names = tuple(prior["plans"])
    plans = {name: available[name] for name in names}
    if json.loads(json.dumps(plans)) != prior["plans"] or "early_late" not in plans:
        raise ValueError("Fixed policies differ from the mediation experiment.")
    attention = [i for i, kind in enumerate(exp.model.config.text_config.layer_types)
                 if kind == "full_attention"]
    wordings = matched_queries(exp)
    queries = {name: exp.ids(text) for name, text in wordings.items()}
    heldout = {name: exp.ids(text) for name, text in HELDOUT_WORDINGS.items()}
    tokens = prior["block_tokens"]
    rows, mismatches = [], []
    for i, (entity, old_value, new_value) in enumerate(TEST_CASES):
        case = shifted_prepare(exp, entity, old_value, new_value, TRAIN_DISTRACTOR)
        if case is None or prior["results"][i]["entity"] != entity:
            raise RuntimeError(f"Case alignment changed for {entity}.")
        texts, _, (old, new), country, (_, archive, country_q), spans = case
        prefixes = [exp.ids(text.removesuffix(TRAIN_DISTRACTOR)) for text in texts]
        cut = spans["code"].stop
        prefix_suffix = prefixes[0][cut:]
        if prefix_suffix != prefixes[1][cut:] or old[0] == new[0]:
            raise RuntimeError("Expected identical continuation and distinct first answer tokens.")
        base, donor = (exp.prefill(prefix[:cut]) for prefix in prefixes)
        clean = exp.replay(prefix_suffix, apply_plans(exp, base, donor, attention, plans), len(names)).past_key_values
        native = {order: exp.replay(tokens[order[0]] + tokens[order[1]], exp.repeat_cache(clean, 1),
                                   len(names)).past_key_values for order in ("AB", "BA")}
        full = graft(exp, native["AB"], native["BA"], exp.recurrent, ("recurrent_states",))
        half = exp.repeat_cache(native["AB"], 1)
        for layer in exp.recurrent:
            half.layers[layer].recurrent_states.lerp_(native["BA"].layers[layer].recurrent_states, .5)
        caches = {"AB": native["AB"], "BA": native["BA"], "half": half, "full": full}
        checks = (("completion", queries["completion"], new), ("question", queries["question"], new),
                  ("archive", archive, old), ("country", country_q, country))
        observed = {name: decode_probes(exp, cache, checks, names, old, new)["early_late"]
                    for name, cache in caches.items()}
        reference = prior["results"][i]["outputs"]
        for arm, label in (("AB", "AB_native"), ("BA", "BA_native"), ("full", "AB_matrices")):
            for probe, score in reference[label]["early_late"].items():
                if observed[arm][probe] != score:
                    mismatches.append([entity, arm, probe])
        selected = next((name for name in CANDIDATES if eligible(observed["AB"], observed[name])), "AB")

        # These readouts are not used to choose a cache.
        heldout_probes = (("notebook_statement", heldout["notebook_statement"], new),
                          ("notebook_question", heldout["notebook_question"], new),
                          ("archive_statement", heldout["archive_statement"], old),
                          ("country_label", heldout["country_label"], country))
        unseen = {name: decode_probes(exp, caches[name], heldout_probes, names, old, new)["early_late"]
                  for name in dict.fromkeys(("AB", "BA", "full", selected))}
        rows.append({"entity": entity, "verification": observed,
                     "selected": selected, "heldout": unseen})
        print(entity, selected, flush=True)
    return {"checkpoint": args.checkpoint.name, "tokenizer_sha256": tokenizer,
            "prior_sha256": sha256(raw).hexdigest(),
            "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "device": args.device, "torch": torch.__version__, "transformers": transformers.__version__,
            "policy": "early_late", "heldout_wordings": HELDOUT_WORDINGS, "heldout_token_ids": heldout,
            "prior_replay_differences": mismatches, "results": rows}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("checkpoint", "prior", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8")
