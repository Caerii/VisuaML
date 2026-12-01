"""Measure reversible sequential residual edits on a local Qwen checkpoint."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

OUT = Path(__file__).resolve().parents[1] / "evidence" / "local-residual-learning.json"
TASKS = (
    ("Norven", " maple"),
    ("Norvic", " cedar"),
    ("Norell", " oak"),
)
DISTRACTORS = (" code", " label", " tag")
TRAIN = (
    "The stockroom label for {} is",
    "According to the inventory sheet, the label for {} is",
    "Inventory codebook: the {} tag reads",
)
TEST = (
    "The warehouse tag for {} says",
    "In the stock catalogue, {} has the code",
    "The clerk checked the ledger: {} is marked",
    "The inventory label assigned to {} is",
)
ANCHORS = (
    "The capital of France is", "Water freezes at zero degrees",
    "An example of a common tree is", "The sky on a clear day is",
    "The shipment was delivered to", "The weather on Monday will be",
    "To solve the equation, first", "She opened the book and read the",
    "The recipe calls for two cups of", "The train arrived at the",
    "The capital of Italy is", "The largest planet in our solar system is",
)


def digest(path):
    with path.open("rb") as source:
        hasher = sha256()
        for block in iter(lambda: source.read(16*1024*1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def capture(model, tokenizer, prompts):
    tokens = tokenizer(prompts, return_tensors="pt", padding=True)
    rows = torch.arange(len(prompts))
    final = tokens.attention_mask.sum(dim=1)-1
    with torch.inference_mode():
        hidden = model.model(**tokens, use_cache=False).last_hidden_state[rows, final].clone()
        return hidden, tokens, final


def execute(model, tokens, final, edits):
    rows = torch.arange(len(final))

    def rewrite(module, args, hidden):
        updated = hidden.clone()
        selected = hidden[rows, final].to(torch.float64)
        for key, direction in edits:
            updated[rows, final] += ((selected @ key)[:, None]*direction).to(updated.dtype)
        return updated

    hook = model.model.norm.register_forward_hook(rewrite) if edits else None
    try:
        with torch.inference_mode():
            return model(**tokens, use_cache=False).logits[rows, final].to(torch.float64)
    finally:
        if hook is not None:
            hook.remove()


def learn_edit(hidden, task_rows, protected_rows, rivals, target, head):
    wanted = torch.cat((torch.ones(len(task_rows)), torch.zeros(len(protected_rows)))).to(torch.float64)
    constraints = hidden[task_rows+protected_rows].to(torch.float64)
    key = torch.linalg.lstsq(constraints, wanted, driver="gelsd", rcond=1e-7).solution
    assert (constraints @ key-wanted).abs().max() < 1e-7
    # Train a rank-one residual steering the target away from the competing
    # memory labels, with a fixed positive boost on calibration examples.
    direction = (head[target]-head[rivals].mean(dim=0)).to(torch.float64)
    direction *= 14/(head[target].to(torch.float64) @ direction)
    return key, direction


def measurements(logits, baseline, targets, train_rows, test_rows, anchors):
    details = []
    for target, train, test in zip(targets, train_rows, test_rows, strict=True):
        def scores(group):
            ranks = (logits[group] > logits[group, target, None]).sum(dim=1)+1
            return {"top1": int((logits[group].argmax(dim=1) == target).sum()), "count": len(group), "ranks": ranks.tolist(),
                    "mean_logit_change": float((logits[group, target]-baseline[group, target]).mean())}
        details.append({"train": scores(train), "unseen_templates": scores(test)})
    observed = logits[anchors].log_softmax(dim=1)
    reference = baseline[anchors].log_softmax(dim=1)
    kl = (reference.exp()*(reference-observed)).sum(dim=1)
    return {"tasks": details, "anchor_kl_mean": float(kl.mean()),
            "anchor_kl_max": float(kl.max()), "anchor_top1_changes": int(
                (logits[anchors].argmax(dim=1)!=baseline[anchors].argmax(dim=1)).sum())}


def evaluate(path):
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    tokenizer.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, dtype=torch.float32, attn_implementation="sdpa"
    ).eval()
    head = model.get_output_embeddings().weight.detach()
    target_tokens = [tokenizer.encode(word, add_special_tokens=False) for _, word in TASKS]
    assert all(len(ids) == 1 for ids in target_tokens)
    targets = [ids[0] for ids in target_tokens]
    distractor_tokens = [tokenizer.encode(word, add_special_tokens=False) for word in DISTRACTORS]
    assert all(len(ids) == 1 for ids in distractor_tokens)
    rivals = [ids[0] for ids in distractor_tokens]
    prompts, train_rows, test_rows = [], [], []
    for entity, _ in TASKS:
        train_rows.append(list(range(len(prompts), len(prompts)+len(TRAIN))))
        prompts.extend(template.format(entity) for template in TRAIN)
        test_rows.append(list(range(len(prompts), len(prompts)+len(TEST))))
        prompts.extend(template.format(entity) for template in TEST)
    anchors = list(range(len(prompts), len(prompts)+len(ANCHORS)))
    prompts.extend(ANCHORS)
    hidden, tokens, final = capture(model, tokenizer, prompts)
    base = execute(model, tokens, final, ())
    # The final readout is linear. Reuse the recorded live activations and
    # verify each complete adapter bank by executing it inside the model.
    arms = {}
    frozen_hidden = hidden.to(torch.float64)
    for protect in (False, True):
        bank, prior, stages = [], [], []
        predicted = base.clone()
        for i, target in enumerate(targets):
            protected = prior+anchors[:4] if protect else []
            key, direction = learn_edit(hidden, train_rows[i], protected, rivals, target, head)
            bank.append((key, direction))
            delta = (frozen_hidden @ key)[:, None]*(head @ direction.to(head.dtype)).to(torch.float64)
            predicted += delta
            live = i == len(targets)-1
            observed = execute(model, tokens, final, bank) if live else predicted
            result = measurements(observed, base, targets, train_rows, test_rows, anchors[4:])
            result["new_task"] = TASKS[i][0]
            result["evaluated_with_live_hook"] = live
            if live:
                error = float((observed-predicted).abs().max())
                assert error < .001, error
                result["readout_prediction_max_error"] = error
            if protect and prior:
                result["protected_prior_training_rows_max_change"] = float(delta[prior].abs().max())
                assert result["protected_prior_training_rows_max_change"] < .0001
            prior.extend(train_rows[i])
            stages.append(result)
        arms["protected" if protect else "unconstrained"] = stages
    restored = execute(model, tokens, final, ())
    assert torch.equal(base, restored)
    return {"model": "Qwen2.5-0.5B", "revision": path.name, "weights_sha256": digest(path/"model.safetensors"),
            "tasks": TASKS, "static_distractors": DISTRACTORS, "train_templates": TRAIN, "test_templates": TEST, "anchor_prompts": ANCHORS,
            "baseline": measurements(base, base, targets, train_rows, test_rows, anchors[4:]),
            "arms": arms, "restoration_bit_exact": True}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    result = evaluate(args.model_dir)
    if args.reload:
        assert json.loads(json.dumps(result)) == json.loads(OUT.read_text(encoding="utf-8"))
        print("Reproduced local checkpoint, intervention effects and restored logits.")
    if args.write:
        OUT.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8", newline="\n")
    for name, stages in result["arms"].items():
        print(name, [{"unseen": [task["unseen_templates"]["top1"] for task in row["tasks"]],
                      "anchor_kl": row["anchor_kl_mean"], "anchor_top1": row["anchor_top1_changes"]} for row in stages])


if __name__ == "__main__":
    main()
