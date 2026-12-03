"""Swap final-token attention reads between two queries of a fixed cache."""

from argparse import ArgumentParser
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path

import torch

from bench_qwen_recall_wording import QUESTIONS
from qwen_attention_code_edit import DISTRACTORS, HOLDOUT, Site, code_records, edited_cache, prepare
from trace_qwen_memory_edit import Experiment


READERS = ((15, 7), (19, 1))
NEIGHBORS = ((15, 6), (19, 0))


def run_step(exp, cache, token, groups, source=None):
    """Capture or replace post-gating reads just before attention output projection."""
    reads = {}
    width = exp.model.config.text_config.head_dim

    def hook(layer):
        def apply(module, args):
            current = args[0]
            reads[layer] = current[:, -1:, :].clone()
            if source is None:
                return
            changed = current.clone()
            for head in groups[layer]:
                span = slice(head * width, (head + 1) * width)
                changed[:, -1:, span] = source[layer][..., span]
            return (changed, *args[1:])
        return apply

    with ExitStack() as stack:
        for layer in groups:
            handle = exp.layers[layer].self_attn.o_proj.register_forward_pre_hook(hook(layer))
            stack.callback(handle.remove)
        result = exp.step([[token]], exp.repeat_cache(cache, 1))
    return result, reads


def score(exp, output, target, old):
    logits = output.logits[0, -1].float()
    token = int(logits.argmax())
    tokens = [token]
    margin = float(logits[target[0]] - logits[old[0]])
    for _ in target[1:]:
        output = exp.step([[token]], output.past_key_values)
        token = int(output.logits[0, -1].argmax())
        tokens.append(token)
    return {"margin": margin, "tokens": tokens, "text": exp.tokenizer.decode(tokens),
            "exact": tokens == target, "old_value": tokens == old}


def before_final(exp, cache, suffix):
    if len(suffix) == 1:
        return cache
    return exp.replay(suffix[:-1], exp.repeat_cache(cache, 1)).past_key_values


def group(sites):
    return {layer: tuple(head for site, head in sites if site == layer)
            for layer, _ in sites}


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    raw = args.footprint.read_bytes()
    config = json.loads(raw)
    tokenizer_hash = sha256((args.checkpoint / "tokenizer.json").read_bytes()).hexdigest()
    if (args.checkpoint.name, tokenizer_hash) != (config["checkpoint"], config["tokenizer_sha256"]):
        raise ValueError("Checkpoint does not match the frozen footprint.")
    records = code_records(tuple(Site(r["layer"], r["head"], r["region"], tuple(r["fields"]))
                                 for r in config["selected_before_pruning"]))
    exp = Experiment(args.checkpoint, args.device)
    questions = {name: exp.ids(QUESTIONS[name]) for name in ("canonical", "question")}
    capture_sites = group(READERS + NEIGHBORS)
    results = []
    for entity, old_value, new_value in HOLDOUT:
        row = {"entity": entity, "reads": {}}
        results.append(row)
        case = prepare(exp, entity, old_value, new_value, DISTRACTORS[1])
        if case is None:
            row["excluded"] = "unaligned cache pair"
            continue
        texts, prefixes, (old, target), _, _, spans = case
        if any(exp.ids(text + QUESTIONS[name]) != prefix + suffix
               for text, prefix in zip(texts, prefixes, strict=True)
               for name, suffix in questions.items()):
            row["excluded"] = "unaligned query"
            continue

        base, donor = (exp.prefill(prefix) for prefix in prefixes)
        edited = edited_cache(exp, base, donor, [records], spans)
        query_caches, clean_reads = {}, {}
        for name, suffix in questions.items():
            query_caches[name] = before_final(exp, edited, suffix)
            output, clean_reads[name] = run_step(exp, query_caches[name], suffix[-1], capture_sites)
            row["reads"][name] = {"unmodified": score(exp, output, target, old)}

        for name, other in (("question", "canonical"), ("canonical", "question")):
            suffix = questions[name]
            cache = query_caches[name]
            arms = {
                "self": (READERS, clean_reads[name]),
                "other_wording_readers": (READERS, clean_reads[other]),
                "other_wording_neighbors": (NEIGHBORS, clean_reads[other]),
                "other_wording_layer15": (READERS[:1], clean_reads[other]),
                "other_wording_layer19": (READERS[1:], clean_reads[other]),
            }
            for arm, (sites, source) in arms.items():
                output, _ = run_step(exp, cache, suffix[-1], group(sites), source)
                row["reads"][name][arm] = score(exp, output, target, old)
            if row["reads"][name]["self"] != row["reads"][name]["unmodified"]:
                raise RuntimeError(f"Self swap changed {entity} {name}")
        print(entity, flush=True)

    return {"checkpoint": args.checkpoint.name, "tokenizer_sha256": tokenizer_hash,
            "footprint_sha256": sha256(raw).hexdigest(),
            "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "torch": torch.__version__, "device": args.device, "readers": READERS,
            "neighbors": NEIGHBORS, "questions": {name: QUESTIONS[name] for name in questions},
            "results": results}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("footprint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8")
