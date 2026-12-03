"""Locate where a physical cache patch can first change query tensors."""

from argparse import ArgumentParser
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path

import torch
from transformers.models.gpt2 import modeling_gpt2
from transformers.models.qwen3_5 import modeling_qwen3_5

from bench_attention_key_value_interaction import NativeGPT, PROMPTS, as_numpy
from bench_guarded_attention_generation import candidate
from bench_qwen_matched_cache_placement import stacked_caches
from trace_qwen_memory_edit import Experiment


@contextmanager
def record_queries(module, layers):
    original = module.eager_attention_forward
    tape = {attn: [] for attn in layers}

    def record(module, q, *args, **kwargs):
        if module in tape:
            tape[module].append(q.detach())
        return original(module, q, *args, **kwargs)

    module.eager_attention_forward = record
    try:
        yield tape
    finally:
        module.eager_attention_forward = original


def distance(query):
    return float((query[0].float() - query[1].float()).abs().max())


@torch.no_grad()
def check(exp, module, layers, prompt):
    text, cue = prompt.rsplit(". ", 1)
    ids, suffix = exp.ids(text + "."), exp.ids(" " + cue)
    base = exp.prefill(ids)
    source, downstream = layers
    layer = base.layers[source.layer_idx]
    slot = len(ids) // 2
    k = layer.keys[0, 0, slot].float().roll(1) * .5
    v = layer.values[0, 0, slot].float().roll(1) * .5
    edited, deltas = candidate(exp, base, source.layer_idx, 0, slot, as_numpy(k), as_numpy(v))
    with record_queries(module, layers) as fixed:
        result = exp.replay(suffix, stacked_caches(exp, [base, edited]), 2)
    top = result.logits[0, -1].float().clone()
    token = int(top.argmax())
    top[token] = -torch.inf
    alternate = int(top.argmax())
    cache = result.past_key_values
    with record_queries(module, layers) as different:
        exp.step([[token], [alternate]], cache)
    if any(not torch.equal(q[0], q[1]) for q in fixed[source]):
        raise AssertionError("A cache patch altered the source-layer query on a fixed token path.")
    return {"source_layer": source.layer_idx, "downstream_layer": downstream.layer_idx,
            "slot": slot, "key_norm": float((deltas[0]**2).sum()**.5),
            "value_norm": float((deltas[1]**2).sum()**.5),
            "fixed_source_max": max(map(distance, fixed[source])),
            "fixed_downstream_max": max(map(distance, fixed[downstream])),
            "exchanged_token_ids": [token, alternate],
            "changed_token_source": distance(different[source][0]),
            "changed_token_downstream": distance(different[downstream][0])}


def run(models, device):
    torch.set_num_threads(2)
    results = {}
    for kind, path in models.items():
        if kind == "qwen":
            exp, module = Experiment(path, device), modeling_qwen3_5
            exp.model.set_attn_implementation("eager")
            layers = [exp.layers[i].self_attn for i in (7, 11)]
        else:
            exp, module = NativeGPT(path), modeling_gpt2
            i = len(exp.layers)//2 - 1
            layers = [exp.layers[j].attn for j in (i, i+1)]
        results[kind] = {"checkpoint": path.name, "rows": [check(exp, module, layers, p) for p in PROMPTS[:4]]}
        print(kind, flush=True)
        del exp, layers
        if kind == "qwen" and torch.cuda.is_available():
            torch.cuda.empty_cache()
    return {"tool_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "families": results, "prompts": PROMPTS[:4]}


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("qwen", "gpt2", "distilgpt2", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    models = {name: getattr(args, name) for name in ("qwen", "gpt2", "distilgpt2")}
    args.output.write_text(json.dumps(run(models, args.device), indent=2, allow_nan=False) + "\n",
                           encoding="utf8")
