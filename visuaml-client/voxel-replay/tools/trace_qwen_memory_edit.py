"""Localize Qwen Gated DeltaNet memory and test selective sequence-cache edits."""
import argparse
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
import json
import random
from statistics import mean

import torch
import transformers
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

from qwen_memory_cases import DISCOVERY, FACT_SUFFIX, RECALL_SUFFIX, TRANSFER, directional, prefix


class Experiment:
    def __init__(self, path, device):
        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = Qwen3_5ForConditionalGeneration.from_pretrained(
            path, dtype=torch.bfloat16, local_files_only=True
        ).eval().to(device)
        self.layers = self.model.model.language_model.layers
        config = self.model.config.text_config
        self.recurrent = tuple(i for i, name in enumerate(config.layer_types) if name == "linear_attention")
        self.heads = config.linear_num_value_heads
        self.head_width = config.linear_value_head_dim

    def ids(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def step(self, tokens, cache=None):
        return self.model(
            input_ids=torch.as_tensor(tokens, device=self.device), past_key_values=cache,
            use_cache=True, logits_to_keep=1,
        )

    def prefill(self, tokens):
        return self.step([tokens]).past_key_values

    def replay(self, suffix, cache, batch=1):
        for token in suffix:
            out = self.step([[token]] * batch, cache)
            cache = out.past_key_values
        return out

    def repeat_cache(self, base, batch):
        cache = deepcopy(base)
        if batch > 1:
            for layer in cache.layers:
                for name in ("recurrent_states", "conv_states", "keys", "values"):
                    tensor = getattr(layer, name, None)
                    if tensor is not None:
                        setattr(layer, name, tensor.repeat_interleave(batch, dim=0))
        return cache

    @staticmethod
    def state(cache, layer):
        return cache.layers[layer].recurrent_states

    def transplant(self, base, donor, groups):
        cache = self.repeat_cache(base, len(groups))
        for row, group in enumerate(groups):
            for layer, head in group:
                self.state(cache, layer)[row, head].copy_(self.state(donor, layer)[0, head])
        return cache

    def margin(self, out, answer_ids):
        values = out.logits[:, -1, answer_ids].float()
        return (values[:, 1] - values[:, 0]).tolist()

    def prepare(self, case, donor_code=None):
        a, b, old, new, code = case
        pa, pb = prefix(a, code), prefix(b, donor_code if donor_code is not None else code)
        before, after = self.ids(pa), self.ids(pb)
        fact, recall = self.ids(FACT_SUFFIX), self.ids(RECALL_SUFFIX)
        choices = [self.ids(old), self.ids(new)]
        if (
            len(before) != len(after)
            or self.ids(pa + FACT_SUFFIX) != before + fact
            or self.ids(pb + FACT_SUFFIX) != after + fact
            or self.ids(pa + RECALL_SUFFIX) != before + recall
            or any(len(ids) != 1 for ids in choices)
            or choices[0] == choices[1]
        ):
            return None
        return before, after, fact, recall, [ids[0] for ids in choices], self.ids(" " + code)

    def scan(self, base, donor, fact, candidates, groups, batch_size):
        values = []
        for i in range(0, len(groups), batch_size):
            chunk = groups[i:i + batch_size]
            # Every chunk has the same-shaped untouched reference to absorb
            # minor numerical differences across CUDA batch shapes.
            arms = [[], *chunk]
            out = self.replay(fact, self.transplant(base, donor, arms), len(arms))
            baseline, *scores = self.margin(out, candidates)
            values.extend(score - baseline for score in scores)
        return values

    def generate_exact(self, suffix, cache, expected):
        out = self.replay(suffix, cache)
        tokens = []
        for i in range(len(expected)):
            token = out.logits[0, -1].argmax().item()
            tokens.append(token)
            if i + 1 < len(expected):
                out = self.step([[token]], out.past_key_values)
        return {"tokens": tokens, "text": self.tokenizer.decode(tokens), "exact": tokens == expected}

    def trace_writes(self, before, after, fact, candidates, group):
        split = next(i for i, (a, b) in enumerate(zip(before, after)) if a != b)
        last = max(i for i, (a, b) in enumerate(zip(before, after)) if a != b)
        updates = []
        for pos in (split - 1, *range(split, len(before))):
            if pos < 0:
                continue
            recipient = self.prefill(before[:pos + 1])
            donor = self.prefill(after[:pos + 1])
            delta = mean(
                (self.state(donor, i)[0, h].float() - self.state(recipient, i)[0, h].float()).norm().item()
                for i, h in group
            )
            both = self.transplant(recipient, donor, [[], group])
            out = self.replay(before[pos + 1:] + fact, both, 2)
            clean, changed = self.margin(out, candidates)
            updates.append({
                "position": pos, "recipient_token": self.tokenizer.decode([before[pos]]),
                "donor_token": self.tokenizer.decode([after[pos]]), "subject_position": split <= pos <= last,
                "mean_head_difference_norm": delta, "donor_margin_shift": changed - clean,
            })
        return updates

    def read_mediation(self, base, donor, fact, candidates, group):
        # Cache edits can affect many downstream reads. Replace the chosen
        # post-gating head outputs with their clean activations on the query.
        by_layer = defaultdict(list)
        for layer, head in group:
            by_layer[layer].append(head)
        activations = defaultdict(list)
        hooks = []

        def record(layer):
            def hook(module, args):
                activations[layer].append(args[0].clone())
            return hook

        def replay_clean(layer, head_indices):
            step_index = 0
            def hook(module, args):
                nonlocal step_index
                current = args[0].clone()
                clean = activations[layer][step_index]
                for head in head_indices:
                    span = slice(head * self.head_width, (head + 1) * self.head_width)
                    current[..., span] = clean[..., span]
                step_index += 1
                return (current, *args[1:])
            return hook

        def register(factory):
            return [
                self.layers[layer].linear_attn.out_proj.register_forward_pre_hook(factory(layer, heads))
                for layer, heads in by_layer.items()
            ]

        try:
            hooks = register(lambda layer, _: record(layer))
            clean = self.margin(self.replay(fact, deepcopy(base)), candidates)[0]
        finally:
            for hook in hooks:
                hook.remove()
        edited = self.margin(self.replay(fact, self.transplant(base, donor, [group])), candidates)[0]
        try:
            hooks = register(replay_clean)
            restored_read = self.margin(self.replay(fact, self.transplant(base, donor, [group])), candidates)[0]
        finally:
            for hook in hooks:
                hook.remove()
        return {"clean": clean, "edited": edited, "clean_reads_restored": restored_read}


@torch.inference_mode()
def run(args):
    exp = Experiment(args.checkpoint, args.device)
    entries = [(layer, head) for layer in exp.recurrent for head in range(exp.heads)]
    layers = [[entry for entry in entries if entry[0] == layer] for layer in exp.recurrent]
    discovery, excluded = [], []
    for case in directional(DISCOVERY):
        prepared = exp.prepare(case)
        if prepared is None:
            excluded.append({"split": "discovery", "case": case})
            continue
        before, after, fact, _, candidates, _ = prepared
        base, donor = exp.prefill(before), exp.prefill(after)
        scores = exp.scan(base, donor, fact, candidates, layers + [[entry] for entry in entries], args.batch)
        discovery.append({"case": case, "layer_shifts": scores[:len(layers)], "head_shifts": scores[len(layers):]})
        print("discovery", case[:2], flush=True)
    if not discovery:
        raise ValueError("No valid discovery pairs")
    head_order = sorted(range(len(entries)), key=lambda i: mean(row["head_shifts"][i] for row in discovery), reverse=True)
    selected = [entries[i] for i in head_order[:args.edit_heads]]
    rng = random.Random(7712)
    # Same layer distribution and same number of complete state heads.
    random_heads = []
    for layer in exp.recurrent:
        count = sum(i == layer for i, _ in selected)
        available = [h for h in range(exp.heads) if (layer, h) not in selected]
        random_heads.extend((layer, h) for h in rng.sample(available, count))

    results = []
    for case in directional(TRANSFER):
        prepared = exp.prepare(case)
        if prepared is None:
            excluded.append({"split": "transfer", "case": case})
            continue
        before, after, fact, recall, candidates, exact = prepared
        base, donor = exp.prefill(before), exp.prefill(after)
        arms = {}
        for name, group in (("clean", []), ("selected", selected), ("matched_random", random_heads), ("all_recurrent", entries)):
            cache = exp.transplant(base, donor, [group])
            out = exp.replay(fact, deepcopy(cache))
            arms[name] = {
                "fact_margin": exp.margin(out, candidates)[0],
                "fact_top_token": exp.tokenizer.decode([out.logits[0, -1].argmax().item()]),
                "recall": exp.generate_exact(recall, cache, exact),
            }
        mediation = exp.read_mediation(base, donor, fact, candidates, selected)
        read_control = exp.read_mediation(base, donor, fact, candidates, random_heads)
        writes = exp.trace_writes(before, after, fact, candidates, selected)
        results.append({
            "case": case, "arms": arms, "write_trace": writes,
            "selected_read_mediation": mediation, "random_read_mediation": read_control,
        })
        print("transfer", case[:2], flush=True)
    if not results:
        raise ValueError("No valid transfer pairs")
    return {
        "checkpoint": args.checkpoint.name, "device": str(exp.device), "torch": torch.__version__,
        "transformers": transformers.__version__, "layers": exp.recurrent, "heads": entries,
        "selected_heads": selected, "matched_random_heads": random_heads, "discovery": discovery,
        "transfer": results, "excluded": excluded,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--edit-heads", type=int, default=12)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2) + "\n", encoding="utf-8")
