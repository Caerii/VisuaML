"""Cross attention and recurrent state between opposite distractor orders."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import torch
import transformers

from bench_qwen2b_selective_matrix_write import TEST_CASES, TRAIN_DISTRACTOR, apply_plans, candidate_plans
from bench_qwen2b_trace_propagation import ATT_FIELDS, REC_FIELDS
from bench_qwen_position_template_shift import shifted_prepare
from bench_qwen_recall_fresh import matched_queries
from qwen_attention_code_edit import generate_batch
from trace_qwen_memory_edit import Experiment


def graft(exp, recipient, source, layers, fields):
    result = exp.repeat_cache(recipient, 1)
    for layer in layers:
        for field in fields:
            getattr(result.layers[layer], field).copy_(getattr(source.layers[layer], field))
    return result


def direct_reads(exp, query, cache, expected, rival, count):
    output = exp.replay(query, exp.repeat_cache(cache, 1), count)
    logits = output.logits[:, -1].float()
    top_values, top_ids = logits.topk(2, dim=-1)
    margins = logits[:, expected[0]] - torch.where(
        top_ids[:, 0] == expected[0], top_values[:, 1], top_values[:, 0]
    )
    contrast = logits[:, expected[0]] - logits[:, rival[0]]
    token = logits.argmax(dim=-1, keepdim=True)
    steps = [token]
    for _ in expected[1:]:
        output = exp.step(token, output.past_key_values)
        token = output.logits[:, -1].argmax(dim=-1, keepdim=True)
        steps.append(token)
    tokens = torch.cat(steps, dim=1).tolist()
    return [{"tokens": ids, "exact": ids == expected, "first_margin": value, "new_minus_old": fixed}
            for ids, value, fixed in zip(tokens, margins.tolist(), contrast.tolist(), strict=True)]


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    raw = args.prior.read_bytes()
    prior = json.loads(raw)
    tokenizer = sha256((args.checkpoint / "tokenizer.json").read_bytes()).hexdigest()
    if (args.checkpoint.name, tokenizer) != (prior["checkpoint"], prior["tokenizer_sha256"]):
        raise ValueError("Checkpoint differs from the distractor-order experiment.")
    exp = Experiment(args.checkpoint, args.device)
    available = candidate_plans(exp.recurrent)
    names = tuple(prior["plans"])
    plans = {name: available[name] for name in names}
    if json.loads(json.dumps(plans)) != prior["plans"]:
        raise ValueError("Memory write policies differ from the original run.")
    attention = [i for i, kind in enumerate(exp.model.config.text_config.layer_types)
                 if kind == "full_attention"]
    queries = {name: exp.ids(text) for name, text in matched_queries(exp).items()}
    tokens = prior["block_tokens"]
    records, replay_differences = [], []
    for i, (entity, old_value, new_value) in enumerate(TEST_CASES):
        case = shifted_prepare(exp, entity, old_value, new_value, TRAIN_DISTRACTOR)
        if case is None:
            raise RuntimeError(f"Shifted prefix alignment changed for {entity}")
        texts, _, (old, new), country, (_, archive, country_q), spans = case
        prefixes = [exp.ids(text.removesuffix(TRAIN_DISTRACTOR)) for text in texts]
        cut = spans["code"].stop
        prefix_suffix = prefixes[0][cut:]
        if not prefix_suffix or prefix_suffix != prefixes[1][cut:] or old[0] == new[0]:
            raise RuntimeError("Expected a shared continuation and distinct first answer tokens.")
        base, donor = (exp.prefill(prefix[:cut]) for prefix in prefixes)
        clean = exp.replay(prefix_suffix, apply_plans(exp, base, donor, attention, plans), len(names)).past_key_values
        native = {
            order: exp.replay(tokens[order[0]] + tokens[order[1]], exp.repeat_cache(clean, 1),
                              len(names)).past_key_values
            for order in ("AB", "BA")
        }
        evaluated = {}
        for recipient, source in (("AB", "BA"), ("BA", "AB")):
            for path, layers, fields in (
                ("native", (), ()), ("attention", attention, ATT_FIELDS),
                ("recurrent", exp.recurrent, REC_FIELDS),
                ("matrices", exp.recurrent, ("recurrent_states",)),
                ("convolution", exp.recurrent, ("conv_states",)),
            ):
                cache = (native[recipient] if path == "native" else
                         graft(exp, native[recipient], native[source], layers, fields))
                direct = direct_reads(exp, queries["question"], cache, new, old, len(names))
                result = {name: {"question": read} for name, read in zip(names, direct, strict=True)}
                if path in ("native", "attention", "recurrent"):
                    for probe, query, expected in (
                        ("completion", queries["completion"], new), ("archive", archive, old),
                        ("country", country_q, country),
                    ):
                        reads = generate_batch(exp, query, exp.repeat_cache(cache, 1), expected, len(names))
                        for name, read in zip(names, reads, strict=True):
                            result[name][probe] = read
                if path == "native":
                    reference = prior["rows"][recipient][i]
                    if reference["entity"] != entity:
                        raise RuntimeError("Prior case ordering changed.")
                    for name, probes in result.items():
                        for label, score in probes.items():
                            check = {key: score[key] for key in ("tokens", "exact", "first_margin")}
                            if check != reference["outputs"][name][label]:
                                replay_differences.append([entity, recipient, name, label])
                evaluated[f"{recipient}_{path}"] = result
        records.append({"entity": entity, "outputs": evaluated})
        print(entity, flush=True)
    return {"checkpoint": args.checkpoint.name, "tokenizer_sha256": tokenizer,
            "prior_sha256": sha256(raw).hexdigest(),
            "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "device": args.device, "torch": torch.__version__, "transformers": transformers.__version__,
            "block_tokens": tokens, "plans": plans, "prior_replay_differences": replay_differences,
            "results": records}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("checkpoint", "prior", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8")
