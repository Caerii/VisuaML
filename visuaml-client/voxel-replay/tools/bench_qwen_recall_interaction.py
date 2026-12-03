"""Separate the interaction inside a gated head from downstream nonlinearity."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import torch

from bench_qwen_recall_fresh import CASES, DISTRACTOR, matched_queries
from bench_qwen_recall_query_gate import HEAD, LAYER, project_step
from bench_qwen_recall_readers import before_final, score
from qwen_attention_code_edit import Site, code_records, edited_cache, prepare
from trace_qwen_memory_edit import Experiment


def read_step(exp, cache, token, source=None, parts=(), replacement=None):
    attn = exp.layers[LAYER].self_attn
    span = slice(HEAD * attn.head_dim, (HEAD + 1) * attn.head_dim)
    reads = []

    def intercept(module, args):
        reads.append(args[0][0, -1, span].clone())
        if replacement is not None:
            changed = args[0].clone()
            changed[0, -1, span] = replacement.to(changed)
            return (changed, *args[1:])

    hook = attn.o_proj.register_forward_pre_hook(intercept)
    try:
        output, _ = project_step(exp, cache, token, source=source, parts=parts)
    finally:
        hook.remove()
    read, = reads
    return output, read


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    raw = args.footprint.read_bytes()
    config = json.loads(raw)
    prior_bytes = args.prior.read_bytes()
    prior = json.loads(prior_bytes)
    tokenizer = sha256((args.checkpoint / "tokenizer.json").read_bytes()).hexdigest()
    footprint_hash = sha256(raw).hexdigest()
    if (args.checkpoint.name, tokenizer, footprint_hash) != (
        prior["checkpoint"], prior["tokenizer_sha256"], prior["footprint_sha256"]
    ):
        raise ValueError("Inputs differ from the prior fresh cohort.")
    records = code_records(tuple(Site(row["layer"], row["head"], row["region"], tuple(row["fields"]))
                                 for row in config["selected_before_pruning"]))
    exp = Experiment(args.checkpoint, args.device)
    wordings = matched_queries(exp)
    suffixes = {name: exp.ids(wording) for name, wording in wordings.items()}
    if wordings != prior["queries"] or suffixes != prior["query_tokens"]:
        raise RuntimeError("Prior queries changed.")
    prior_by_entity = {row["entity"]: row["reads"]["question"] for row in prior["results"]}
    rows = []
    for entity, old_value, new_value in CASES:
        _, prefixes, (old, target), _, _, spans = prepare(exp, entity, old_value, new_value, DISTRACTOR)
        base, donor = (exp.prefill(prefix) for prefix in prefixes)
        edited = edited_cache(exp, base, donor, [records], spans)
        completion = suffixes["completion"]
        _, source = project_step(exp, before_final(exp, edited, completion), completion[-1])
        question = suffixes["question"]
        cache = before_final(exp, edited, question)
        native, heads = {}, {}
        for arm, parts in {"unmodified": (), "query": (0,), "gate": (1,), "joint": (0, 1)}.items():
            output, head = read_step(exp, cache, question[-1], source=source if parts else None, parts=parts)
            native[arm] = score(exp, output, target, old)
            heads[arm] = head.float()
            if native[arm] != prior_by_entity[entity][arm]:
                raise RuntimeError(f"Native replay changed for {entity} {arm}")

        origin = heads["unmodified"]
        # For g*r, this factorial difference is (g1-g0)*(r1-r0) in real arithmetic.
        additive = heads["query"] + heads["gate"] - origin
        interaction = heads["joint"] - additive
        injected = {}
        for arm, tensor in {"additive_only": additive, "interaction_only": origin + interaction,
                            "reconstructed_joint": additive + interaction}.items():
            output, _ = read_step(exp, cache, question[-1], replacement=tensor)
            injected[arm] = score(exp, output, target, old)
        if injected["reconstructed_joint"] != native["joint"]:
            raise RuntimeError(f"Head-local reconstruction changed the native joint result for {entity}")
        rows.append({"entity": entity, "native": native, "injected": injected,
                     "head_l2": {name: float(value.norm()) for name, value in {
                         "query_delta": heads["query"] - origin, "gate_delta": heads["gate"] - origin,
                         "interaction": interaction, "joint_delta": heads["joint"] - origin,
                     }.items()}})
        print(entity, flush=True)
    return {"checkpoint": args.checkpoint.name, "tokenizer_sha256": tokenizer,
            "footprint_sha256": footprint_hash, "prior_sha256": sha256(prior_bytes).hexdigest(),
            "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "torch": torch.__version__, "device": args.device, "layer": LAYER, "head": HEAD,
            "results": rows}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("checkpoint", "footprint", "prior", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8")
