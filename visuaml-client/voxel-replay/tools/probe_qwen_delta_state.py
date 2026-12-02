"""Test whether replacing Qwen's recurrent cache moves a factual prediction."""
import argparse
import copy
import json
from pathlib import Path

import torch
import transformers
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration


PAIRS = {
    "capitals": [
        ("France", "Italy", " Paris", " Rome"),
        ("Japan", "China", " Tokyo", " Beijing"),
        ("Russia", "Spain", " Moscow", " Madrid"),
        ("Sweden", "Norway", " Stockholm", " Oslo"),
        ("Germany", "Austria", " Berlin", " Vienna"),
        ("Greece", "Egypt", " Athens", " Cairo"),
        ("Portugal", "Ireland", " Lisbon", " Dublin"),
        ("Mexico", "Canada", " Mexico", " Ottawa"),
    ],
    "colors": [
        ("snow", "grass", " white", " green"),
        ("coal", "milk", " black", " white"),
        ("blood", "charcoal", " red", " black"),
        ("gold", "silver", " yellow", " gray"),
    ],
    "quotes": [
        ("silver", "yellow", " silver", " yellow"),
        ("blue", "green", " blue", " green"),
        ("apple", "bread", " apple", " bread"),
        ("cloud", "stone", " cloud", " stone"),
    ],
}


def prompts(kind, a, b):
    if kind == "capitals":
        return f"The country is {a}.", f"The country is {b}.", " The capital city is"
    if kind == "colors":
        return f"The object is {a}.", f"The object is {b}.", " Its usual color is"
    return f'Write down the word "{a}".', f'Write down the word "{b}".', " The word I wrote down was"


@torch.inference_mode()
def run(path, device):
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        path, local_files_only=True, dtype=torch.bfloat16
    ).eval().to(device)
    layer_types = model.config.text_config.layer_types
    recurrent = [i for i, kind in enumerate(layer_types) if kind == "linear_attention"]
    full = [i for i, kind in enumerate(layer_types) if kind == "full_attention"]

    def ids(text):
        return tokenizer.encode(text, add_special_tokens=False)

    def forward(tokens, cache=None):
        input_ids = torch.tensor([tokens], device=device)
        return model(input_ids=input_ids, past_key_values=cache, use_cache=True, logits_to_keep=1)

    def continuations(base, donor, suffix, candidates):
        def patch(names):
            cache = copy.deepcopy(base)
            for name, layers in names:
                for i in layers:
                    getattr(cache.layers[i], name).copy_(getattr(donor.layers[i], name))
            return cache

        restored = patch([("recurrent_states", recurrent)])
        for i in recurrent:
            restored.layers[i].recurrent_states.copy_(base.layers[i].recurrent_states)
        measurements = {}
        for name, cache in (
            ("recipient", copy.deepcopy(base)),
            ("restore", restored),
            ("recurrent_only", patch([("recurrent_states", recurrent)])),
            ("conv_only", patch([("conv_states", recurrent)])),
            ("kv_only", patch([("keys", full), ("values", full)])),
            ("all_cache", copy.deepcopy(donor)),
        ):
            # This backend reads the recurrent cache only on single-token steps.
            out = cache
            for token in suffix[:-1]:
                out = forward([token], out).past_key_values
            logits = forward(suffix[-1:], out).logits[0, -1].float()
            a, b = logits[candidates].tolist()
            measurements[name] = {"donor_minus_recipient_logit": b - a}
        return measurements

    results, exclusions = [], []
    state_shape = None
    for kind, pairs in PAIRS.items():
        for a, b, answer_a, answer_b in pairs:
            for source, target, ans_source, ans_target in (
                (a, b, answer_a, answer_b), (b, a, answer_b, answer_a)
            ):
                prefix_a, prefix_b, suffix_text = prompts(kind, source, target)
                before, after, suffix = ids(prefix_a), ids(prefix_b), ids(suffix_text)
                answers = [ids(text) for text in (ans_source, ans_target)]
                if (
                    len(before) != len(after)
                    or ids(prefix_a + suffix_text) != before + suffix
                    or ids(prefix_b + suffix_text) != after + suffix
                    or any(len(v) != 1 for v in answers)
                    or answers[0] == answers[1]
                ):
                    exclusions.append({"kind": kind, "recipient": source, "donor": target})
                    continue
                base = forward(before).past_key_values
                donor = forward(after).past_key_values
                state_shape = list(base.layers[recurrent[0]].recurrent_states.shape)
                scores = continuations(base, donor, suffix, [v[0] for v in answers])
                assert scores["recipient"] == scores["restore"], "Restoration did not reproduce the prediction."
                results.append({
                    "kind": kind, "recipient": source, "donor": target,
                    "prefix_tokens": len(before), "scores": scores,
                })
    if not results:
        raise ValueError("No tokenization-matched pairs")
    return {
        "checkpoint": Path(path).name, "torch": torch.__version__,
        "transformers": transformers.__version__, "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "recurrent_layers": recurrent, "full_attention_layers": full,
        "recurrent_tensor_shape": state_shape, "pairs": results, "tokenization_exclusions": exclusions,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    result = run(args.checkpoint, torch.device(args.device))
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
