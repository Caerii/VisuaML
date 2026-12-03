"""Measure prefix-region interventions and singular values of cache differences."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import torch

from bench_qwen_recall_fresh import CASES, DISTRACTOR, matched_queries
from bench_qwen_recall_write_coverage import footprint
from qwen_attention_code_edit import edited_cache, generate_batch, prepare
from trace_qwen_memory_edit import Experiment


REGIONS = ("before_code", "code", "after_code", "distractor_tail")
ARMS = {"old": (), "full": REGIONS}
ARMS.update({f"only_{region}": (region,) for region in REGIONS})
ARMS.update({f"without_{region}": tuple(other for other in REGIONS if other != region)
             for region in REGIONS})


def spectrum(base, donor, layers, span):
    # Rows are token positions. Columns combine layer, head, K/V and feature.
    columns = []
    for layer in layers:
        for field in ("keys", "values"):
            old = getattr(base.layers[layer], field)[0, :, span, :].transpose(0, 1)
            new = getattr(donor.layers[layer], field)[0, :, span, :].transpose(0, 1)
            columns.append((new.float() - old.float()).flatten(1))
    matrix = torch.cat(columns, dim=1).cpu().double()
    values = torch.linalg.svdvals(matrix)
    energy = values.square().sum().item()
    return {"shape": list(matrix.shape), "singular_values": values.tolist(),
            "frobenius_norm": energy ** .5,
            "stable_rank": energy / values[0].square().item() if energy else 0.0}


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    raw = args.prior.read_bytes()
    prior = json.loads(raw)
    tokenizer = sha256((args.checkpoint / "tokenizer.json").read_bytes()).hexdigest()
    if (args.checkpoint.name, tokenizer) != (prior["checkpoint"], prior["tokenizer_sha256"]):
        raise ValueError("Inputs differ from the earlier Qwen 2B cache-path study.")
    exp = Experiment(args.checkpoint, args.device)
    config = exp.model.config.text_config
    layers = tuple(prior["attention_layers"])
    if list(layers) != [i for i, kind in enumerate(config.layer_types) if kind == "full_attention"]:
        raise ValueError("Attention geometry changed.")
    wordings = matched_queries(exp)
    queries = {name: exp.ids(text) for name, text in wordings.items()}
    plans = {name: tuple(site for region in regions
                        for site in footprint(layers, config.num_key_value_heads, region))
             for name, regions in ARMS.items()}
    rows = []
    for entity, previous, updated in CASES:
        case = prepare(exp, entity, previous, updated, DISTRACTOR)
        if case is None:
            raise RuntimeError(f"Earlier aligned case no longer aligns for {entity}")
        texts, ids, (old, target), country, (_, archive, country_q), spans = case
        if any(exp.ids(text + wording) != prefix + queries[name]
               for text, prefix in zip(texts, ids, strict=True)
               for name, wording in wordings.items()):
            raise RuntimeError(f"Question boundary changed for {entity}")
        cut = spans["distractor"].start
        spans.update(before_code=slice(0, spans["code"].start),
                     after_code=slice(spans["code"].stop, cut),
                     distractor_tail=slice(cut, len(ids[0])))
        base, donor = (exp.prefill(prefix) for prefix in ids)
        spectra = {region: spectrum(base, donor, layers, spans[region]) for region in REGIONS}
        outputs = {name: {} for name in plans}
        names = tuple(plans)
        for start in range(0, len(names), 5):
            group = names[start:start + 5]
            batch = edited_cache(exp, base, donor, [plans[name] for name in group], spans)
            for probe, suffix, answer in (
                ("completion", queries["completion"], target), ("question", queries["question"], target),
                ("archive", archive, old), ("country", country_q, country),
            ):
                results = generate_batch(exp, suffix, exp.repeat_cache(batch, 1), answer, len(group))
                for name, result in zip(group, results, strict=True):
                    outputs[name][probe] = result
        rows.append({"entity": entity, "old": previous, "new": updated,
                     "region_spans": {name: [spans[name].start, spans[name].stop] for name in REGIONS},
                     "spectra": spectra, "outputs": outputs})
        print(entity, flush=True)
    return {"checkpoint": args.checkpoint.name, "tokenizer_sha256": tokenizer,
            "prior_sha256": sha256(raw).hexdigest(),
            "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "torch": torch.__version__, "device": args.device, "attention_layers": layers,
            "queries": wordings, "arms": ARMS, "results": rows}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("checkpoint", "prior", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8")
