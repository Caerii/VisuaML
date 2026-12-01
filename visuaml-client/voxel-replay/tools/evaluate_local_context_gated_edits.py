"""Test whether a learned context gate localizes sequential edits in Qwen."""
from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path
import re

import numpy as np
import torch

import evaluate_local_residual_learning as base

OUT = base.OUT.with_name("local-context-gated-edits.json")
DOMAINS = {
    "inventory": {
        "train": ("The stockroom label for {} is", "Inventory codebook: the {} tag reads",
                  "The warehouse assigns {} the following inventory label:"),
        "test": ("The warehouse tag for {} says", "The clerk checked the stock ledger: {} is marked",
                 "The inventory label assigned to {} is", "In the stock catalogue, {} has the code",
                 "On the storage bin, the code printed beside {} is"),
    },
    "orchard": {
        "train": ("The tree cultivar planted in orchard plot {} is",
                  "The orchard records identify the tree in plot {} as",
                  "In the grove, the cultivated variety at {} is"),
        "test": ("The fruit grower describes the variety of trees in section {} as",
                 "The nursery guide names the trees growing at {} as",
                 "From the planting survey, the tree species at {} is",
                 "The rows of trees in grove {} consist of",
                 "At plot {}, gardeners grow the following cultivar:"),
    },
}
NEGATIVE_TRAIN = (
    "The date of the next shipment to {} is", "The novel set in {} begins with",
    "According to the map, {} lies beside", "The manager of {} announced that",
    "A recipe titled {} calls for", "The weather forecast for {} is",
)
NEGATIVE_TEST = (
    "The assistant returned from {} around", "The new train service at {} starts",
    "The founding year of {} was", "Tomorrow's report about {} will discuss",
    "A visitor described the main street in {} as",
)
MARGIN_CALIBRATION = (
    "The orchard manager meeting at {} starts", "The stockroom's deadline to inspect {} is",
    "The gardener working near {} called because", "The inventory entry counts how many items arrived at {}:",
    "The grove beside {} was flooded in", "The warehouse manager sent {} a message about",
    "The fruit harvest at {} was delayed because", "The clerk misplaced the shipment from {} on",
)
NEAR_TEST = (
    "In the warehouse file, the last inspection date for {} is",
    "The stockroom clerk asks when the crates from {} will",
    "The orchard manager asked why the trees beside {}",
    "The nursery estimate for the delivery cost to {} is",
    "The harvest records for {} identify the season of the last frost as",
)
SEQUENCE = (
    ("Norven", "inventory", " maple"), ("Norvic", "orchard", " cherry"),
    ("Norell", "inventory", " oak"), ("Norven", "orchard", " apple"),
    ("Norvic", "inventory", " cedar"), ("Norell", "orchard", " plum"),
)
NAMES = tuple(dict.fromkeys(row[0] for row in SEQUENCE))


def rows_for(prompts, group):
    index = list(range(len(prompts), len(prompts)+len(group)))
    prompts.extend(group)
    return index


def make_prompts():
    prompts = []
    training, testing = [], []
    for name, context, _ in SEQUENCE:
        training.append(rows_for(prompts, [template.format(name) for template in DOMAINS[context]["train"]]))
        testing.append(rows_for(prompts, [template.format(name) for template in DOMAINS[context]["test"]]))
    negative_train = rows_for(prompts, [template.format("Valmor") for template in NEGATIVE_TRAIN])
    negatives = rows_for(prompts, [template.format(name) for name in NAMES for template in NEGATIVE_TEST])
    multi = rows_for(prompts, [
        "The inventory lists Norven and Norvic. The tag under the second name reads",
        "The orchard notes for Norvic and Norell say the latter grows",
        "The orchard logs list Norven and Norell. Of those, the cultivar under the former is",
    ])
    unrelated = rows_for(prompts, list(base.ANCHORS[4:]))
    margin_calibration = rows_for(prompts, [template.format("Valmor") for template in MARGIN_CALIBRATION])
    near = rows_for(prompts, [template.format(name) for name in NAMES for template in NEAR_TEST])
    return prompts, training, testing, negative_train, negatives, multi, unrelated, margin_calibration, near


def canonical(prompt):
    # Mask registered strings and the calibration placeholder. Fit only the
    # context decision here, independently of the entity and its stored value.
    return re.sub(r"\b(?:"+"|".join((*NAMES, "Valmor"))+r")\b", "Valmor", prompt)


def encode(model, tokenizer, prompts, edits=None):
    outputs = []
    for start in range(0, len(prompts), 12):
        tokens = tokenizer(prompts[start:start+12], return_tensors="pt", padding=True)
        rows = torch.arange(len(tokens.input_ids))
        final = tokens.attention_mask.sum(dim=1)-1
        def hook(module, args, output):
            result = output.clone()
            edit = edits[start:start+len(rows)].to(output.dtype)
            result[rows, final] += edit
            return result
        subscription = model.model.norm.register_forward_hook(hook) if edits is not None else None
        try:
            with torch.inference_mode():
                activations = model.model(**tokens, use_cache=False).last_hidden_state
                outputs.append(activations[rows, final].clone())
        finally:
            if subscription is not None:
                subscription.remove()
    return torch.cat(outputs)


def scope_classifier(context_vectors, calibration, negative_train, margin_calibration):
    # Infer a context from its anonymous residual vector. All prototype
    # examples are training templates. Keep an explicit abstention class.
    context_vectors = torch.nn.functional.normalize(context_vectors.to(torch.float64))
    groups = {kind: context_vectors[inds] for kind, inds in calibration.items()}
    groups["other"] = context_vectors[negative_train]
    labels = tuple(groups)
    scores = torch.stack([(context_vectors @ vectors.T).max(dim=1).values for vectors in groups.values()], dim=1)
    top, positions = scores.topk(2, dim=1)
    margin = (top[:, 0]-top[:, 1]).tolist()
    predicted = [labels[i] for i in positions[:, 0].tolist()]
    thresholds = {kind: max((margin[row] for row in margin_calibration if predicted[row] == kind),
                            default=0.) for kind in calibration}
    conservative = [kind if kind == "other" or gap > thresholds[kind] else "other"
                    for kind, gap in zip(predicted, margin, strict=True)]
    return predicted, conservative, thresholds


def logits(hidden, head):
    with torch.inference_mode():
        return (hidden @ head.T).to(torch.float64)


def heldout_stats(observed, baseline, target_ids, testing, completed, negatives, multi, unrelated, near):
    predictions = observed.argmax(dim=1)
    base_predictions = baseline.argmax(dim=1)
    result = {"prior_top1": 0, "current_top1": 0}
    for idx, rows in enumerate(testing[:completed]):
        key = "current_top1" if idx == completed-1 else "prior_top1"
        result[key] += int((predictions[rows] == target_ids[idx]).sum())
    result["heldout_top1"] = result["prior_top1"]+result["current_top1"]
    for key, group in (("same_name_negative", negatives), ("multi_name", multi), ("unrelated", unrelated),
                       ("near_scope_negative", near)):
        p, q = baseline[group].log_softmax(-1), observed[group].log_softmax(-1)
        result[f"{key}_top1_changes"] = int((predictions[group] != base_predictions[group]).sum())
        result[f"{key}_mean_kl"] = float((p.exp()*(p-q)).sum(dim=-1).mean())
    return result


def test(path):
    tokenizer = base.AutoTokenizer.from_pretrained(path, local_files_only=True)
    tokenizer.padding_side = "right"
    model = base.AutoModelForCausalLM.from_pretrained(path, local_files_only=True, dtype=torch.float32,
                                                     attn_implementation="sdpa").eval()
    head = model.get_output_embeddings().weight.detach()
    prompts, training, testing, negative_train, negatives, multi, unrelated, margin_calibration, near = make_prompts()
    anonymized = [canonical(prompt) for prompt in prompts]
    unique = tuple(dict.fromkeys(anonymized))
    position = {text: i for i, text in enumerate(unique)}
    context_vectors = encode(model, tokenizer, list(unique))[[position[text] for text in anonymized]]
    hidden = encode(model, tokenizer, prompts)
    baseline = logits(hidden, head)
    calibration = {kind: next(training[i] for i, row in enumerate(SEQUENCE) if row[1] == kind) for kind in DOMAINS}
    predicted_scopes, cautious_scopes, thresholds = scope_classifier(
        context_vectors, calibration, negative_train, margin_calibration
    )
    target_ids = [tokenizer.encode(value, add_special_tokens=False) for _, _, value in SEQUENCE]
    rival_ids = [tokenizer.encode(value, add_special_tokens=False) for value in base.DISTRACTORS]
    assert all(len(tokens) == 1 for tokens in target_ids+rival_ids)
    target_ids = [value[0] for value in target_ids]
    rivals = [value[0] for value in rival_ids]
    observed_names = [tuple(name for name in NAMES if re.search(r"\b"+name+r"\b", prompt)) for prompt in prompts]
    arms = {}
    for arm in ("protected_linear", "name_only", "name_and_learned_context", "calibrated_abstention"):
        scopes = cautious_scopes if arm == "calibrated_abstention" else predicted_scopes
        records = []
        aggregate = torch.zeros_like(hidden, dtype=torch.float64)
        prior = []
        for step, (entity, kind, _) in enumerate(SEQUENCE):
            key, direction = base.learn_edit(hidden, training[step], prior+negative_train, rivals, target_ids[step], head)
            if arm == "protected_linear":
                strength = hidden.to(torch.float64) @ key
            else:
                strength = torch.tensor([names == (entity,) and
                                         (arm == "name_only" or scopes[row] == kind)
                                         for row, names in enumerate(observed_names)], dtype=torch.float64)
            aggregate += strength[:, None]*direction
            active = hidden+aggregate.to(hidden.dtype)
            stats = heldout_stats(logits(active, head), baseline, target_ids, testing, step+1,
                                  negatives, multi, unrelated, near)
            stats["fit_prior_max_residual_change"] = float((strength[prior, None]*direction).abs().max()) if prior else 0.
            records.append(stats)
            prior.extend(training[step])
        if arm in ("name_and_learned_context", "calibrated_abstention"):
            edited = encode(model, tokenizer, prompts, aggregate)
            expected = hidden+aggregate.to(hidden.dtype)
            gap = float((edited-expected).abs().max())
            assert gap < 1e-6
            assert heldout_stats(logits(edited, head), baseline, target_ids, testing, len(SEQUENCE),
                                 negatives, multi, unrelated, near) == {
                key: value for key, value in records[-1].items() if key != "fit_prior_max_residual_change"
            }
            records[-1]["live_residual_error"] = gap
        arms[arm] = records
    restored = encode(model, tokenizer, prompts)
    assert torch.equal(restored, hidden)
    return {"format": "visuaml-context-gated-edits-v1", "checkpoint": path.name,
            "weights_sha256": base.digest(path/"model.safetensors"),
            "prompts": prompts, "context_prediction": predicted_scopes, "conservative_prediction": cautious_scopes,
            "confidence_thresholds": thresholds, "tasks": SEQUENCE,
            "split": {"fitting": training, "heldout": testing, "calibration_negative": negative_train,
                      "same_name_negative": negatives, "multi_name": multi, "unrelated": unrelated,
                      "margin_calibration": margin_calibration, "near_scope_negative": near},
            "arms": arms, "restored_bit_exact": True}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--write", action="store_true")
    group.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    result = test(args.model_dir)
    if args.write:
        OUT.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8", newline="\n")
    if args.reload:
        assert json.loads(json.dumps(result)) == json.loads(OUT.read_text(encoding="utf-8"))
        print("Reproduced all sequential edits and checkpoint restoration.")
    print(json.dumps({arm: rows[-1] for arm, rows in result["arms"].items()}, indent=2))


if __name__ == "__main__":
    main()
