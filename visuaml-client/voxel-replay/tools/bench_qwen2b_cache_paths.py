"""Separate attention-history and recurrent-state contributions to recall."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import torch
import transformers

from bench_qwen_recall_fresh import CASES, DISTRACTOR, matched_queries
from bench_qwen_recall_write_coverage import footprint
from qwen_attention_code_edit import edited_cache, generate_batch, prepare
from trace_qwen_memory_edit import Experiment


ARMS = (
    ("unedited", "none", ()),
    ("code_attention", "code", ()),
    ("full_attention", "all", ()),
    ("recurrent_buffers", "none", ("recurrent_states", "conv_states")),
    ("code_attention_and_recurrent", "code", ("recurrent_states", "conv_states")),
    ("full_attention_and_recurrent", "all", ("recurrent_states", "conv_states")),
    ("convolution_only", "none", ("conv_states",)),
    ("recurrent_matrices_only", "none", ("recurrent_states",)),
)


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    raw = args.prior.read_bytes()
    prior = json.loads(raw)
    tokenizer = sha256((args.checkpoint / "tokenizer.json").read_bytes()).hexdigest()
    if (args.checkpoint.name, tokenizer) != (prior["checkpoint"], prior["tokenizer_sha256"]):
        raise ValueError("Checkpoint differs from the write-coverage run.")
    exp = Experiment(args.checkpoint, args.device)
    cfg = exp.model.config.text_config
    attention = tuple(i for i, kind in enumerate(cfg.layer_types) if kind == "full_attention")
    if list(attention) != prior["layers"] or cfg.num_key_value_heads != prior["kv_heads"]:
        raise ValueError("Attention geometry changed.")
    wordings = matched_queries(exp)
    suffixes = {name: exp.ids(text) for name, text in wordings.items()}
    plans = [() if region == "none" else footprint(attention, cfg.num_key_value_heads, region)
             for _, region, _ in ARMS]
    rows = []
    for entity, old_value, new_value in CASES:
        case = prepare(exp, entity, old_value, new_value, DISTRACTOR)
        if case is None:
            raise RuntimeError(f"Earlier aligned case no longer aligns for {entity}")
        texts, prefixes, (old, target), country, (_, archive, country_q), spans = case
        if any(exp.ids(text + wording) != prefix + suffixes[name]
               for text, prefix in zip(texts, prefixes, strict=True)
               for name, wording in wordings.items()):
            raise RuntimeError(f"Question boundary changed for {entity}")
        base, donor = (exp.prefill(prefix) for prefix in prefixes)
        batch = edited_cache(exp, base, donor, plans, spans)
        for row, (_, _, fields) in enumerate(ARMS):
            for layer in exp.recurrent:
                for field in fields:
                    dest = getattr(batch.layers[layer], field)
                    source = getattr(donor.layers[layer], field)
                    dest[row].copy_(source[0])
        # Verify that the union of interventions reproduces every donor tensor.
        joint_index = next(i for i, (name, _, _) in enumerate(ARMS)
                           if name == "full_attention_and_recurrent")
        for index, layer in enumerate(donor.layers):
            for field in ("keys", "values", "recurrent_states", "conv_states"):
                source = getattr(layer, field, None)
                if source is not None and not torch.equal(
                    source[0], getattr(batch.layers[index], field)[joint_index]
                ):
                    raise RuntimeError(f"Joint cache differs at {index}.{field}")
        outputs = {name: {} for name, _, _ in ARMS}
        outputs["corrected_text"] = {}
        for label, query, expected in (
            ("completion", suffixes["completion"], target), ("question", suffixes["question"], target),
            ("archive", archive, old), ("country", country_q, country),
        ):
            measured = generate_batch(exp, query, exp.repeat_cache(batch, 1), expected, len(ARMS))
            for (name, _, _), read in zip(ARMS, measured, strict=True):
                outputs[name][label] = read
            outputs["corrected_text"][label] = generate_batch(
                exp, query, exp.repeat_cache(donor, 1), expected, 1
            )[0]
        rows.append({"entity": entity, "old": old_value, "new": new_value,
                     "joint_matches_donor_tensors": True, "outputs": outputs})
        print(entity, flush=True)
    return {"checkpoint": args.checkpoint.name, "tokenizer_sha256": tokenizer,
            "prior_sha256": sha256(raw).hexdigest(),
            "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "torch": torch.__version__, "transformers": transformers.__version__,
            "device": args.device, "attention_layers": attention,
            "recurrent_layers": exp.recurrent, "arms": ARMS, "results": rows}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("checkpoint", "prior", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8")
