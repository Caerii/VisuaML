"""Test whether a larger notebook-token write restores Qwen 2B recall."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import torch
import transformers

from bench_qwen_recall_fresh import CASES, DISTRACTOR, matched_queries
from qwen_attention_code_edit import FIELDS, Site, edited_cache, generate_batch, prepare
from trace_qwen_memory_edit import Experiment


def footprint(layers, heads, region="code", fields=FIELDS):
    return tuple(Site(layer, head, region, fields) for layer in layers for head in range(heads))


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    frozen_bytes = args.footprint.read_bytes()
    frozen = json.loads(frozen_bytes)
    prior_bytes = args.prior.read_bytes()
    prior = json.loads(prior_bytes)
    tokenizer = sha256((args.checkpoint / "tokenizer.json").read_bytes()).hexdigest()
    footprint_hash = sha256(frozen_bytes).hexdigest()
    if (args.checkpoint.name, tokenizer, footprint_hash) != (
        prior["checkpoint"], prior["tokenizer_sha256"], prior["footprint_sha256"]
    ):
        raise ValueError("Inputs differ from the 2B transfer experiment.")
    exp = Experiment(args.checkpoint, args.device)
    config = exp.model.config.text_config
    layers = tuple(i for i, kind in enumerate(config.layer_types) if kind == "full_attention")
    heads = config.num_key_value_heads
    early, late = layers[:len(layers) // 2], layers[len(layers) // 2:]
    arms = {
        "unedited": (),
        "frozen": tuple(Site(r["layer"], r["head"], r["region"], tuple(r["fields"]))
                        for r in frozen["selected_before_pruning"]),
        "all_code": footprint(layers, heads),
        "early_code": footprint(early, heads),
        "late_code": footprint(late, heads),
        "all_code_keys": footprint(layers, heads, fields=("keys",)),
        "all_code_values": footprint(layers, heads, fields=("values",)),
        "all_offsite": footprint(layers, heads, region="distractor"),
    }
    wordings = matched_queries(exp)
    queries = {name: exp.ids(text) for name, text in wordings.items()}
    if queries != prior["query_tokens"]:
        raise RuntimeError("Query tokens changed since the transfer study.")
    rows = []
    for entity, previous, updated in CASES:
        case = prepare(exp, entity, previous, updated, DISTRACTOR)
        if case is None:
            rows.append({"entity": entity, "excluded": "unaligned cache pair"})
            continue
        texts, prefixes, (old, target), country, (_, archive_q, country_q), spans = case
        if any(exp.ids(text + wordings[name]) != prefix + suffix
               for text, prefix in zip(texts, prefixes, strict=True)
               for name, suffix in queries.items()):
            rows.append({"entity": entity, "excluded": "unaligned question"})
            continue
        spans["length"] = len(prefixes[0])
        old_cache, donor = (exp.prefill(prefix) for prefix in prefixes)
        batch = edited_cache(exp, old_cache, donor, list(arms.values()), spans)
        outputs = {name: {} for name in (*arms, "corrected_text")}
        for probe, suffix, expected in (
            ("completion", queries["completion"], target), ("question", queries["question"], target),
            ("archive", archive_q, old), ("country", country_q, country),
        ):
            scored = generate_batch(exp, suffix, exp.repeat_cache(batch, 1), expected, len(arms))
            for name, result in zip(arms, scored, strict=True):
                outputs[name][probe] = result
            outputs["corrected_text"][probe] = generate_batch(
                exp, suffix, exp.repeat_cache(donor, 1), expected, 1
            )[0]
        scalars = {name: sum(len(range(*spans[site.region].indices(spans["length"]))) *
                             len(site.fields) * config.head_dim for site in sites)
                   for name, sites in arms.items()}
        if scalars["all_code"] != scalars["all_offsite"]:
            raise RuntimeError(f"Offsite control has a different size for {entity}")
        rows.append({"entity": entity, "old": previous, "new": updated,
                     "copied_scalars": scalars, "outputs": outputs})
        print(entity, flush=True)
    return {"checkpoint": args.checkpoint.name, "tokenizer_sha256": tokenizer,
            "footprint_sha256": footprint_hash, "prior_sha256": sha256(prior_bytes).hexdigest(),
            "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "torch": torch.__version__, "transformers": transformers.__version__,
            "device": args.device, "layers": layers, "kv_heads": heads, "results": rows}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("checkpoint", "footprint", "prior", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8")
