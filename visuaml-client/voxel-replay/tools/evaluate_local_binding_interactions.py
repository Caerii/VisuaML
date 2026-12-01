"""Measure how frozen GPT-2 and Qwen compose two cue interventions."""
from argparse import ArgumentParser
from contextlib import ExitStack
import json
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import LocalEntryNotFoundError
from transformers import AutoModelForCausalLM, AutoTokenizer

OUT = Path(__file__).resolve().parents[1] / "evidence" / "local-binding-interactions.json"
MODELS = {"gpt2": ("openai-community/gpt2", "607a30d783dfa663caf39e06633721c8d4cfcd7e"),
          "qwen": ("Qwen/Qwen2.5-0.5B", "060db6499f32faf8b98477b0a26969ef7d8b9987")}
NAMES = {
    "train": (("John", "Mary"), ("David", "Lisa"), ("Robert", "Susan"), ("Paul", "Anna"),
              ("James", "Sarah"), ("Daniel", "Emma")),
    "development": (("Peter", "Julia"), ("Mark", "Rachel"), ("Thomas", "Alice")),
    "test": (("Michael", "Helen"), ("Kevin", "Emily"), ("Steve", "Laura"), ("George", "Grace"),
             ("Henry", "Linda"), ("Charles", "Diana")),
}
PATTERNS = {
    "train": ("When {a} and {b} went to the store, {repeat} gave a bottle of milk to",
              "After {a} and {b} entered the kitchen, {repeat} handed a bag to"),
    "development": ("When {a} and {b} arrived at the office, {repeat} passed a letter to",),
    "test": ("When {a} and {b} got to the beach, {repeat} gave a towel to",
             "After {a} and {b} sat down at the cafe, {repeat} handed a menu to"),
}
ORDER = torch.tensor((1., 1., -1., -1.), dtype=torch.float64)
ROLE = torch.tensor((1., -1., 1., -1.), dtype=torch.float64)
LABEL = ORDER * ROLE
RANK = 4
BATCH = 12


def quartets(split, tokenizer):
    rows, keys = [], []
    for names in NAMES[split]:
        labels = tuple(tokenizer.encode(" "+word, add_special_tokens=False) for word in names)
        if any(len(ids) != 1 for ids in labels):
            raise ValueError(f"expected single-token continuations for {names}: {labels}")
        for text in PATTERNS[split]:
            for first, second in (names, names[::-1]):
                for repeat in (second, first):
                    rows.append(text.format(a=first, b=second, repeat=repeat))
                    keys.append(tuple(ids[0] for ids in labels))
    return tokenizer(rows, padding=True, return_tensors="pt", add_special_tokens=False), torch.tensor(keys)


class Probe:
    def __init__(self, alias):
        name, self.revision = MODELS[alias]
        for cache in (None, Path.home()/".cache"/"huggingface"/"hub"):
            try:
                weights = hf_hub_download(name, "model.safetensors", revision=self.revision,
                                          local_files_only=True, cache_dir=cache)
                break
            except LocalEntryNotFoundError:
                continue
        else:
            raise FileNotFoundError(f"cached safetensors missing for {name}@{self.revision}")
        location = Path(weights).parent
        self.tokenizer = AutoTokenizer.from_pretrained(location, local_files_only=True)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "right"
        model = AutoModelForCausalLM.from_pretrained(location, local_files_only=True, dtype=torch.float32,
                                                      attn_implementation="eager").eval()
        self.model = model.base_model
        self.blocks = self.model.h if alias == "gpt2" else self.model.layers
        self.head = model.get_output_embeddings().weight.detach()

    @torch.inference_mode()
    def run(self, encoding, keys, *, capture=(), edit_layer=None, edits=None):
        contrasts = []
        captures = {layer: [] for layer in capture}
        total = len(keys)
        for start in range(0, total, BATCH):
            end = min(start+BATCH, total)
            batch = {name: encoding[name][start:end] for name in ("input_ids", "attention_mask")}
            final = batch["attention_mask"].sum(dim=1)-1
            index = torch.arange(end-start)
            with ExitStack() as scope:
                def hook_for(layer):
                    def hook(_mod, _args, value):
                        sequence = value[0] if isinstance(value, tuple) else value
                        if layer in captures:
                            captures[layer].append(sequence[index, final].detach().to(torch.float64))
                        if layer != edit_layer:
                            return None
                        changed = sequence.clone()
                        changed[index, final] += edits[start:end].to(sequence.dtype)
                        return (changed, *value[1:]) if isinstance(value, tuple) else changed
                    return hook

                for layer in sorted(set(capture) | ({edit_layer} if edit_layer is not None else set())):
                    handle = self.blocks[layer].register_forward_hook(hook_for(layer))
                    scope.callback(handle.remove)
                out = self.model(**batch, use_cache=False).last_hidden_state[index, final]
            direction = self.head[keys[start:end, 0]] - self.head[keys[start:end, 1]]
            contrasts.append((out.to(torch.float64)*direction).sum(dim=-1))
        return torch.cat(contrasts), {layer: torch.cat(chunks) for layer, chunks in captures.items()}


def role_basis(training):
    shaped = training.reshape(-1, 4, training.shape[-1])
    contrasts = (ROLE[None,:,None]*shaped).mean(dim=1)
    _, singular, axes = torch.linalg.svd(contrasts, full_matrices=False)
    return axes[:RANK].T, singular[:RANK]


def donor_arms(hidden, basis, generator):
    donor = hidden.reshape(-1, 2, hidden.shape[-1]).flip(1).reshape_as(hidden)
    delta = donor-hidden
    projected = delta @ basis @ basis.T
    random = torch.linalg.qr(torch.randn(basis.shape, dtype=basis.dtype, generator=generator)).Q
    placebo = delta @ random @ random.T
    placebo *= projected.norm(dim=1, keepdim=True)/torch.clamp_min(placebo.norm(dim=1, keepdim=True), 1e-12)
    return {"full_donor": delta, "role_subspace": projected, "equal_norm_random": placebo,
            "orthogonal_remainder": delta-projected}


def causal_scores(baseline, logits):
    label = LABEL.repeat(len(baseline)//4)
    original_correct = label * baseline > 0
    reached = label * logits < 0
    return {"mean_shift_toward_donor": float((label*(baseline-logits)).mean()),
            "changed_correct_original_to_donor": int((original_correct & reached).sum()),
            "eligible_original_correct": int(original_correct.sum())}


def slice_encoding(encoding, selection):
    return {name: value[selection] for name, value in encoding.items()}


def joint_intervention(probe, data, layer, hidden, clean):
    encoding, keys = data
    anchors = torch.arange(0, len(keys), 4)
    shape = hidden.reshape(-1, 4, hidden.shape[-1])
    repeat = shape[:,1]-shape[:,0]
    order = shape[:,2]-shape[:,0]
    # Change both directions at one position on the same original input text.
    tones = torch.cat((torch.zeros_like(order), order, repeat, order+repeat))
    repeated = anchors.repeat(4)
    outputs, _ = probe.run(slice_encoding(encoding, repeated), keys[repeated], edit_layer=layer, edits=tones)
    sham, a, b, both = outputs.reshape(4, -1)
    mixed = (both - a) - (b - sham)
    natural = (clean.reshape(-1,4)*LABEL).sum(dim=1)
    linear_direction = probe.head[keys[anchors,0]]-probe.head[keys[anchors,1]]
    # A linear map on these same perturbation vectors has zero mixed contrast.
    closure = ((order+repeat)*linear_direction).sum(1)-(order*linear_direction).sum(1)-(repeat*linear_direction).sum(1)
    assert closure.abs().max() < 1e-10
    return {"held_out_quartets": len(anchors), "mean_abs_live_mixed_contrast": float(mixed.abs().mean()),
            "max_abs_linear_head_contrast": float(closure.abs().max()),
            "max_abs_sham_vs_clean": float((sham-clean[anchors]).abs().max()),
            "mean_natural_mixed_contrast": float(natural.mean()),
            "arm_margins": {"sham": sham.tolist(), "order": a.tolist(), "repeat": b.tolist(), "joint": both.tolist()},
            "live_contrasts": mixed.tolist(), "natural_contrasts": natural.tolist()}


def evaluate_model(alias):
    probe = Probe(alias)
    data = {split: quartets(split, probe.tokenizer) for split in NAMES}
    count = len(probe.blocks)
    layers = (count//2-1, count-3)
    baseline, captures = {}, {}
    for split, values in data.items():
        baseline[split], captures[split] = probe.run(*values, capture=layers)
    development = []
    for layer in layers:
        basis, singular = role_basis(captures["train"][layer])
        arms = donor_arms(captures["development"][layer], basis, torch.Generator().manual_seed(30191+layer))
        options = {}
        for name in ("role_subspace", "equal_norm_random"):
            result, _ = probe.run(*data["development"], edit_layer=layer, edits=arms[name])
            options[name] = causal_scores(baseline["development"], result)["mean_shift_toward_donor"]
        development.append({"layer": layer, "scores": options, "singular": singular.tolist()})
    selected = max(development, key=lambda row: row["scores"]["role_subspace"]-row["scores"]["equal_norm_random"])
    layer = selected["layer"]
    basis, _ = role_basis(captures["train"][layer])
    held = captures["test"][layer]
    effects = {}
    for name, direction in donor_arms(held, basis, torch.Generator().manual_seed(48112+layer)).items():
        result, _ = probe.run(*data["test"], edit_layer=layer, edits=direction)
        effects[name] = causal_scores(baseline["test"], result)
    mixed = joint_intervention(probe, data["test"], layer, held, baseline["test"])
    restored, _ = probe.run(*data["test"])
    assert torch.equal(restored, baseline["test"])
    label = LABEL.repeat(len(restored)//4)
    return {"revision": probe.revision, "layers": count, "selected_zero_based_block": layer,
            "development": development, "held_out_pairwise_correct": int((label*restored > 0).sum()),
            "held_out_rows": len(restored), "effects": effects, "mixed": mixed,
            "clean_readout_restored_bitwise": True}


def main():
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--write", action="store_true")
    modes.add_argument("--reload", action="store_true")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    report = {"format": "visuaml-local-binding-interactions-v1", "rank": RANK,
              "threads": torch.get_num_threads(), "torch": str(torch.__version__), "models": {}}
    for alias in MODELS:
        report["models"][alias] = evaluate_model(alias)
        row = report["models"][alias]
        print(alias, row["held_out_pairwise_correct"], row["held_out_rows"], row["effects"],
              row["mixed"]["mean_abs_live_mixed_contrast"], flush=True)
    if args.write:
        OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    if args.reload:
        assert json.loads(OUT.read_text(encoding="utf-8")) == report
        print("Reproduced both frozen model intervention receipts.")


if __name__ == "__main__":
    main()
