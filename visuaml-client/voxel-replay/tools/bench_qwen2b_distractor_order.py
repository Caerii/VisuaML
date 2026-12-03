"""Test distractor word order with matched tokens and sequence lengths."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import torch
import transformers

from bench_qwen2b_selective_matrix_write import TEST_CASES, TRAIN_DISTRACTOR, apply_plans, candidate_plans, policy_score
from bench_qwen_position_template_shift import shifted_prepare
from bench_qwen_recall_fresh import matched_queries
from qwen_attention_code_edit import generate_batch
from trace_qwen_memory_edit import Experiment


BLOCK_A = "\nThe lantern went out."
BLOCK_B_CANDIDATES = ("\nThe baker swept floors.", "\nThe truck drove away.",
                      "\nThe worker closed shop.", "\nThe clerk paused.")
CONTEXTS = ("", "A", "B", "AA", "AB", "BA", "BB")


def choose_blocks(exp):
    left = exp.ids(BLOCK_A)
    for text in BLOCK_B_CANDIDATES:
        right = exp.ids(text)
        if len(left) == len(right) and Counter(left) != Counter(right):
            return {"A": left, "B": right}, {"A": BLOCK_A, "B": text}
    raise RuntimeError("No predefined block pair has equal token length.")


def outputs(exp, batch, count, names, probes):
    results = {name: {} for name in names}
    for label, query, expected in probes:
        scores = generate_batch(exp, query, exp.repeat_cache(batch, 1), expected, count)
        for name, score in zip(names, scores, strict=True):
            results[name][label] = score
    return results


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    raw = args.prior.read_bytes()
    prior = json.loads(raw)
    tokenizer = sha256((args.checkpoint / "tokenizer.json").read_bytes()).hexdigest()
    if (args.checkpoint.name, tokenizer) != (prior["checkpoint"], prior["tokenizer_sha256"]):
        raise ValueError("Checkpoint differs from the distractor factorial.")
    exp = Experiment(args.checkpoint, args.device)
    all_plans = candidate_plans(exp.recurrent)
    if any(json.loads(json.dumps(all_plans[name])) != plan for name, plan in prior["plans"].items()):
        raise ValueError("Frozen policy differs from the distractor factorial.")
    names = tuple(prior["plans"])
    plans = {name: all_plans[name] for name in names}
    attention = [i for i, kind in enumerate(exp.model.config.text_config.layer_types) if kind == "full_attention"]
    queries = {name: exp.ids(text) for name, text in matched_queries(exp).items()}
    tokens, block_text = choose_blocks(exp)
    appended = {name: [token for letter in name for token in tokens[letter]] for name in CONTEXTS}
    if Counter(appended["AB"]) != Counter(appended["BA"]) or appended["AB"] == appended["BA"]:
        raise RuntimeError("The order comparison must preserve the token multiset.")
    rows = {context: [] for context in CONTEXTS}

    for entity, old_value, new_value in TEST_CASES:
        case = shifted_prepare(exp, entity, old_value, new_value, TRAIN_DISTRACTOR)
        if case is None:
            raise RuntimeError(f"Unaligned shifted prefix for {entity}")
        texts, _, (old, new), country, (_, archive, country_query), spans = case
        # Encode the prefix without any distractor, then append controlled token blocks.
        prefixes = [exp.ids(text.removesuffix(TRAIN_DISTRACTOR)) for text in texts]
        cut = spans["code"].stop
        continuation = prefixes[0][cut:]
        if not continuation or continuation != prefixes[1][cut:]:
            raise RuntimeError("The common prefix suffix must match before appending blocks.")
        base, donor = (exp.prefill(prefix[:cut]) for prefix in prefixes)
        batch = apply_plans(exp, base, donor, attention, plans)
        clean = exp.replay(continuation, batch, len(plans)).past_key_values
        probes = (("completion", queries["completion"], new), ("question", queries["question"], new),
                  ("archive", archive, old), ("country", country_query, country))
        one_block = {
            name: exp.replay(tokens[name], exp.repeat_cache(clean, 1), len(plans)).past_key_values
            for name in ("A", "B")
        }
        for context in CONTEXTS:
            if not context:
                cache = clean
            elif len(context) == 1:
                cache = one_block[context]
            else:
                cache = exp.replay(tokens[context[-1]], exp.repeat_cache(one_block[context[0]], 1),
                                   len(plans)).past_key_values
            result = outputs(exp, cache, len(plans), names, probes)
            rows[context].append({"entity": entity, "outputs": result})
        print(entity, flush=True)
    return {"checkpoint": args.checkpoint.name, "tokenizer_sha256": tokenizer,
            "prior_sha256": sha256(raw).hexdigest(),
            "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "device": args.device, "torch": torch.__version__, "transformers": transformers.__version__,
            "block_text": block_text, "block_tokens": tokens, "appended_tokens": appended,
            "plans": plans, "selected": prior["selected"],
            "scores": {context: {name: policy_score(cases, name) for name in names}
                       for context, cases in rows.items()}, "rows": rows}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("checkpoint", "prior", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8")
