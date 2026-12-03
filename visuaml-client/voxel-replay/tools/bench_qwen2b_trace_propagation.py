"""Track what regenerates the donor attention trace after a cache write."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import torch
import transformers

from bench_qwen2b_shared_write_basis import DISTRACTOR, TEST_CASES
from bench_qwen_position_template_shift import shifted_prepare
from bench_qwen_recall_fresh import matched_queries
from qwen_attention_code_edit import generate_batch, prepare
from trace_qwen_memory_edit import Experiment


ARMS = ("old", "attention", "recurrent", "both", "duplicate_both")
ATT_FIELDS = ("keys", "values")
REC_FIELDS = ("recurrent_states", "conv_states")


def make_batch(exp, base, donor, layers):
    batch = exp.repeat_cache(base, len(ARMS))
    groups = [(layers, ATT_FIELDS, (1, 3, 4)), (exp.recurrent, REC_FIELDS, (2, 3, 4))]
    for indices, fields, rows in groups:
        for layer in indices:
            for field in fields:
                dest = getattr(batch.layers[layer], field)
                source = getattr(donor.layers[layer], field)[0]
                for row in rows:
                    dest[row].copy_(source)
    return batch


def latest_attention(batch, layers):
    chunks = [getattr(batch.layers[layer], field)[:, :, -1].flatten(1)
              for layer in layers for field in ATT_FIELDS]
    return torch.cat(chunks, dim=1).cpu().double()


def trace_row(values):
    old, attention, recurrent, both, reference = values
    torch.testing.assert_close(both, reference, rtol=0, atol=0)
    delta = both - old
    a, r = attention - old, recurrent - old
    interaction = delta - a - r
    norm_sq = float(delta @ delta)
    components = {"attention": a, "recurrent": r, "interaction": interaction}
    return {"donor_norm": norm_sq ** .5,
            "norms": {name: float(value.norm()) for name, value in components.items()},
            "donor_projection": {name: float(value @ delta) / norm_sq if norm_sq else None
                                 for name, value in components.items()}}


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    raw = args.prior.read_bytes()
    prior = json.loads(raw)
    tokenizer = sha256((args.checkpoint / "tokenizer.json").read_bytes()).hexdigest()
    if (args.checkpoint.name, tokenizer) != (prior["checkpoint"], prior["tokenizer_sha256"]):
        raise ValueError("Checkpoint differs from the template-shift run.")
    exp = Experiment(args.checkpoint, args.device)
    layers = [i for i, kind in enumerate(exp.model.config.text_config.layer_types) if kind == "full_attention"]
    wordings = matched_queries(exp)
    queries = {name: exp.ids(text) for name, text in wordings.items()}
    rows = []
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
                raise RuntimeError("The post-write tokens must be identical.")
            base, donor = (exp.prefill(prefix[:cut]) for prefix in prefixes)
            batch = make_batch(exp, base, donor, layers)
            trajectory = []
            for offset, token in enumerate(suffix):
                batch = exp.step([[token]] * len(ARMS), batch).past_key_values
                trajectory.append({"offset": offset, "token": token,
                                   "text": exp.tokenizer.decode([token]),
                                   "in_distractor": cut + offset >= spans["distractor"].start,
                                   **trace_row(latest_attention(batch, layers))})
            full_donor = exp.prefill(prefixes[1])
            native = latest_attention(full_donor, layers)[0]
            replay = latest_attention(batch, layers)[3]
            endpoint_delta = float((replay - native).norm())
            outputs = {name: {} for name in ARMS}
            for probe, query, answer in (
                ("completion", queries["completion"], target), ("question", queries["question"], target),
                ("archive", archive, archive_value), ("country", country_q, country),
            ):
                reads = generate_batch(exp, query, exp.repeat_cache(batch, 1), answer, len(ARMS))
                if reads[3] != reads[4]:
                    raise RuntimeError(f"Duplicate donor read differs for {entity}/{template}/{probe}")
                for name, read in zip(ARMS, reads, strict=True):
                    outputs[name][probe] = read
            rows.append({"entity": entity, "template": template, "cut": cut,
                         "terminal_donor_replay_l2": endpoint_delta,
                         "trajectory": trajectory, "outputs": outputs})
            print(entity, template, flush=True)
    return {"checkpoint": args.checkpoint.name, "tokenizer_sha256": tokenizer,
            "prior_sha256": sha256(raw).hexdigest(),
            "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "torch": torch.__version__, "transformers": transformers.__version__,
            "device": args.device, "attention_layers": layers,
            "recurrent_layers": exp.recurrent, "results": rows}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("checkpoint", "prior", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8")
