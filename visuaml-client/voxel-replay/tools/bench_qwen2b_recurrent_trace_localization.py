"""Localize the recurrent buffers that regenerate later attention records."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import torch
import transformers

from bench_qwen2b_shared_write_basis import DISTRACTOR, TEST_CASES
from bench_qwen2b_trace_propagation import ATT_FIELDS, REC_FIELDS, latest_attention
from bench_qwen_position_template_shift import shifted_prepare
from bench_qwen_recall_fresh import matched_queries
from qwen_attention_code_edit import generate_batch, prepare
from trace_qwen_memory_edit import Experiment


def make_plans(attention, recurrent):
    def records(layers, fields):
        return [(layer, field) for layer in layers for field in fields]

    att = records(attention, ATT_FIELDS)
    rec = records(recurrent, REC_FIELDS)
    matrices = records(recurrent, ("recurrent_states",))
    conv = records(recurrent, ("conv_states",))
    if len(recurrent) % 3:
        raise ValueError("This protocol uses three equal recurrent layer bands.")
    width = len(recurrent) // 3
    return {
        "old": [], "attention": att, "recurrent": rec,
        "matrices": matrices, "convolution": conv,
        "early": records(recurrent[:width], REC_FIELDS),
        "middle": records(recurrent[width:2 * width], REC_FIELDS),
        "late": records(recurrent[2 * width:], REC_FIELDS),
        "attention_and_matrices": att + matrices, "both": att + rec,
    }


def make_batch(exp, base, donor, plans):
    batch = exp.repeat_cache(base, len(plans))
    for row, fields in enumerate(plans.values()):
        for layer, field in fields:
            dest = getattr(batch.layers[layer], field)[row]
            dest.copy_(getattr(donor.layers[layer], field)[0])
    for layer, field in plans["both"]:
        if not torch.equal(getattr(batch.layers[layer], field)[-1], getattr(donor.layers[layer], field)[0]):
            raise RuntimeError("Joint intervention did not reconstruct the donor cache.")
    return batch


def summarize_trace(values, layers, names):
    # Each node comprises the key/value changes emitted by one attention layer.
    delta = values - values[:, :1]
    delta = delta.reshape(delta.shape[0], len(names), len(layers), -1)
    joint = delta[:, -1:]
    dimensions = (0, 3)
    energy = joint.square().sum(dim=dimensions)[0]
    projection = (delta * joint).sum(dim=dimensions)
    error = (delta - joint).square().sum(dim=dimensions)
    results = {}
    for index, name in enumerate(names):
        results[name] = {
            "projection": float(projection[index].sum() / energy.sum()),
            "relative_error": float((error[index].sum() / energy.sum()).sqrt()),
            "by_attention_layer": {
                str(layer): {"projection": float(projection[index, j] / energy[j]),
                             "relative_error": float((error[index, j] / energy[j]).sqrt())}
                for j, layer in enumerate(layers) if energy[j] > 0
            },
        }
    return {"donor_energy": float(energy.sum()), "arms": results}


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    raw = args.prior.read_bytes()
    prior = json.loads(raw)
    tokenizer = sha256((args.checkpoint / "tokenizer.json").read_bytes()).hexdigest()
    if (args.checkpoint.name, tokenizer) != (prior["checkpoint"], prior["tokenizer_sha256"]):
        raise ValueError("Checkpoint differs from the original propagation run.")
    exp = Experiment(args.checkpoint, args.device)
    layers = prior["attention_layers"]
    if list(exp.recurrent) != prior["recurrent_layers"]:
        raise ValueError("Recurrent layer layout changed.")
    plans = make_plans(layers, exp.recurrent)
    wordings = matched_queries(exp)
    queries = {name: exp.ids(text) for name, text in wordings.items()}
    results = []
    for entity, old, new in TEST_CASES:
        for template, prepare_case in (("original", prepare), ("insertion", shifted_prepare)):
            case = prepare_case(exp, entity, old, new, DISTRACTOR)
            if case is None:
                raise RuntimeError(f"Prefix alignment changed for {entity}/{template}")
            texts, prefixes, (archive_value, target), country, (_, archive, country_q), spans = case
            if any(exp.ids(text + wording) != prefix + queries[name]
                   for text, prefix in zip(texts, prefixes, strict=True)
                   for name, wording in wordings.items()):
                raise RuntimeError(f"Query alignment changed for {entity}/{template}")
            cut = spans["code"].stop
            suffix = prefixes[0][cut:]
            if suffix != prefixes[1][cut:]:
                raise RuntimeError("Post-write tokens differ between the prefixes.")
            base, donor = (exp.prefill(prefix[:cut]) for prefix in prefixes)
            batch = make_batch(exp, base, donor, plans)
            frames = []
            for token in suffix:
                batch = exp.step([[token]] * len(plans), batch).past_key_values
                frames.append(latest_attention(batch, layers))
            boundary = spans["distractor"].start - cut
            segments = {"before_distractor": summarize_trace(torch.stack(frames[:boundary]), layers, tuple(plans)),
                        "distractor": summarize_trace(torch.stack(frames[boundary:]), layers, tuple(plans))}
            outputs = {name: {} for name in plans}
            for probe, query, answer in (
                ("completion", queries["completion"], target), ("question", queries["question"], target),
                ("archive", archive, archive_value), ("country", country_q, country),
            ):
                reads = generate_batch(exp, query, exp.repeat_cache(batch, 1), answer, len(plans))
                for name, read in zip(plans, reads, strict=True):
                    outputs[name][probe] = read
            results.append({"entity": entity, "template": template, "segments": segments, "outputs": outputs})
            print(entity, template, flush=True)
    return {"checkpoint": args.checkpoint.name, "tokenizer_sha256": tokenizer,
            "prior_sha256": sha256(raw).hexdigest(),
            "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "device": args.device, "torch": torch.__version__, "transformers": transformers.__version__,
            "attention_layers": layers, "recurrent_layers": exp.recurrent,
            "plans": plans, "results": results}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("checkpoint", "prior", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8")
