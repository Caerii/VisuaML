"""Intervene separately on the native query and gate of a recall head."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import torch
import transformers

from bench_qwen_recall_readers import before_final, score
from bench_qwen_recall_wording import QUESTIONS
from qwen_attention_code_edit import DISTRACTORS, HOLDOUT, Site, code_records, edited_cache, prepare
from trace_qwen_memory_edit import Experiment


LAYER = 15
HEAD = 7
NEIGHBOR = 6


def project_step(exp, cache, token, head=HEAD, source=None, parts=()):
    """Swap pre-normalization coordinates before the native rotary transform."""
    attn = exp.layers[LAYER].self_attn
    captured = {}

    def intercept(module, args, output):
        # q_proj lays out [query, gate] consecutively inside each head.
        shaped = output.reshape(*output.shape[:-1], -1, 2, attn.head_dim)
        captured["projection"] = shaped[0, -1].clone()
        if source is None:
            return
        changed = shaped.clone()
        for part in parts:
            changed[0, -1, head, part] = source[head, part]
        return changed.reshape_as(output)

    handle = attn.q_proj.register_forward_hook(intercept)
    try:
        output = exp.step([[token]], exp.repeat_cache(cache, 1))
    finally:
        handle.remove()
    if "projection" not in captured:
        raise RuntimeError("The intervention did not reach the selected projection.")
    return output, captured["projection"]


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    footprint = args.footprint.read_bytes()
    config = json.loads(footprint)
    prior_bytes = args.prior.read_bytes()
    prior = json.loads(prior_bytes)
    tokenizer = sha256((args.checkpoint / "tokenizer.json").read_bytes()).hexdigest()
    if (args.checkpoint.name, tokenizer) != (config["checkpoint"], config["tokenizer_sha256"]):
        raise ValueError("Checkpoint does not match the frozen footprint.")
    footprint_hash = sha256(footprint).hexdigest()
    if (prior["checkpoint"], prior["tokenizer_sha256"], prior["footprint_sha256"]) != (
        args.checkpoint.name, tokenizer, footprint_hash
    ):
        raise ValueError("Prior reader replay does not match the intervention inputs.")
    records = code_records(tuple(Site(row["layer"], row["head"], row["region"], tuple(row["fields"]))
                                 for row in config["selected_before_pruning"]))
    prior_by_entity = {row["entity"]: row["reads"] for row in prior["results"]}
    exp = Experiment(args.checkpoint, args.device)
    queries = {name: exp.ids(QUESTIONS[name]) for name in ("canonical", "question")}
    results = []
    for entity, old_value, new_value in HOLDOUT:
        case = prepare(exp, entity, old_value, new_value, DISTRACTORS[1])
        if case is None:
            raise RuntimeError(f"Unexpected cache alignment failure for {entity}")
        texts, prefixes, (old, target), _, _, spans = case
        if any(exp.ids(text + QUESTIONS[name]) != prefix + suffix
               for text, prefix in zip(texts, prefixes, strict=True)
               for name, suffix in queries.items()):
            raise RuntimeError(f"Unexpected query alignment failure for {entity}")
        base, donor = (exp.prefill(prefix) for prefix in prefixes)
        edited = edited_cache(exp, base, donor, [records], spans)
        caches, projections, reads = {}, {}, {}
        for name, suffix in queries.items():
            caches[name] = before_final(exp, edited, suffix)
            output, projections[name] = project_step(exp, caches[name], suffix[-1])
            baseline = score(exp, output, target, old)
            if baseline != prior_by_entity[entity][name]["unmodified"]:
                raise RuntimeError(f"Prior baseline changed for {entity} {name}")
            reads[name] = {"unmodified": baseline}
        for name, other in (("question", "canonical"), ("canonical", "question")):
            arms = {
                "self": (HEAD, projections[name], (0, 1)),
                "query": (HEAD, projections[other], (0,)),
                "gate": (HEAD, projections[other], (1,)),
                "query_and_gate": (HEAD, projections[other], (0, 1)),
                "neighbor_query": (NEIGHBOR, projections[other], (0,)),
            }
            for arm, (head, source, parts) in arms.items():
                output, raw = project_step(exp, caches[name], queries[name][-1], head, source, parts)
                if not torch.equal(raw, projections[name]):
                    raise RuntimeError(f"Projection input drift for {entity} {name}")
                reads[name][arm] = score(exp, output, target, old)
            if reads[name]["self"] != reads[name]["unmodified"]:
                raise RuntimeError(f"Self swap changed {entity} {name}")
        results.append({"entity": entity, "reads": reads})
        print(entity, flush=True)
    return {
        "checkpoint": args.checkpoint.name, "tokenizer_sha256": tokenizer,
        "footprint_sha256": footprint_hash, "prior_sha256": sha256(prior_bytes).hexdigest(),
        "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "device": args.device, "torch": torch.__version__, "transformers": transformers.__version__,
        "layer": LAYER, "head": HEAD, "neighbor": NEIGHBOR, "results": results,
    }


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("checkpoint", "footprint", "prior", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8")
