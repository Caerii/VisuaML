"""Locate a requested field from frozen Qwen states without a test-time span."""
from argparse import ArgumentParser
import json

import torch

import evaluate_local_attribute_router as prior

base = prior.base
OUT = base.OUT.with_name("local-field-locator.json")
# Syntax, context wordings and field names are held out as groups.
FORMATS = {
    "train": (
        "From the {topic} record of Valmor, give {wanted}; ignore {rejected}. Answer:",
        "Look up Valmor in the {topic}. Do not give {rejected}; report {wanted}. Answer:",
        "I first asked for {rejected} in the {topic} entry for Valmor. Instead, return {wanted}. Answer:",
        "For Valmor's {topic} entry, I need {wanted}, not {rejected}. Answer:",
    ),
    "development": (
        "In the {topic} entry for Valmor, skip {rejected} and tell me {wanted}. Answer:",
        "For Valmor in the {topic}, report {wanted}; leave out {rejected}. Answer:",
    ),
    "test": (
        "A colleague wants {rejected}, but what I need from the {topic} record for Valmor is {wanted}. Answer:",
        "The {topic} file on Valmor contains both. Use {wanted} as the answer; {rejected} was mentioned only as an alternative.",
        "Update to my {topic} request about Valmor: disregard {rejected}. My actual question is about {wanted}.",
        "Please tell me {wanted} for Valmor from the {topic} file. Do not tell me {rejected}.",
    ),
}
FIELDS = {
    "train": (
        ("stockroom", "inventory", "label", "price"), ("warehouse", "inventory", "code", "count"),
        ("orchard", "orchard", "cultivar", "cost"), ("grove", "orchard", "tree variety", "spacing"),
    ),
    "development": (
        ("depot", "inventory", "bin marking", "inspection date"),
        ("planting register", "orchard", "type of tree", "delivery fee"),
    ),
    "test": (
        ("storage ledger", "inventory", "identifying mark", "quantity"),
        ("stock catalogue", "inventory", "item reference", "arrival time"),
        ("greenhouse file", "orchard", "plant variety", "inspection time"),
        ("fruit grower log", "orchard", "kind of tree", "harvest date"),
    ),
}


def fixture_rows():
    rows = []
    for split, formats in FORMATS.items():
        for format_index, template in enumerate(formats):
            for topic, label, target, other in FIELDS[split]:
                for wanted, rejected, kind in ((target, other, label), (other, target, "other")):
                    scaffold = template.format(topic=topic, wanted="<<want>>", rejected="<<reject>>")
                    first = scaffold.index("<<want>>") < scaffold.index("<<reject>>")
                    if first:
                        start = scaffold.index("<<want>>")
                        text = scaffold.replace("<<want>>", wanted).replace("<<reject>>", rejected)
                    else:
                        text = scaffold.replace("<<reject>>", rejected)
                        start = text.index("<<want>>")
                        text = text.replace("<<want>>", wanted)
                    rows.append({"split": split, "format": format_index, "group": topic, "text": text,
                                 "wanted": [start, start+len(wanted)], "label": prior.LABELS.index(kind)})
    return rows


def read_model(model, tokenizer, rows):
    inputs = tokenizer([row["text"] for row in rows], return_tensors="pt", padding=True, return_offsets_mapping=True)
    spans = inputs.pop("offset_mapping")
    final = inputs.attention_mask.sum(1)-1
    depths = (0, 1, len(model.model.layers)//2, len(model.model.layers))
    saved = {depth: [] for depth in depths}
    with torch.inference_mode():
        for start in range(0, len(rows), 12):
            result = model.model(**{name: value[start:start+12] for name, value in inputs.items()},
                                 use_cache=False, output_hidden_states=True)
            for depth in depths:
                saved[depth].append(result.hidden_states[depth].clone())
    # Store span annotations only as separate supervision and evaluation data.
    # The actual selector scores the full attention mask, independent of spans.
    keys = torch.tensor([row["wanted"] for row in rows])
    span_mask = ((spans[:, :, 0] < keys[:, None, 1]) & (spans[:, :, 1] > keys[:, None, 0])
                 & inputs.attention_mask.bool())
    assert span_mask.any(dim=1).all()
    last = (span_mask*torch.arange(span_mask.shape[1])).max(1).values
    return {depth: torch.cat(parts).to(torch.float64) for depth, parts in saved.items()}, inputs.attention_mask.bool(), final, span_mask, last


def fit_pointer(feature, mask, last, count):
    # A paired margin regression ranks the annotated end token above every
    # other token in its own training prompt. Each prompt has equal weight.
    idx = torch.arange(count)
    negative = mask[:count].clone()
    negative[idx, last[:count]] = False
    weights = negative.sum(1).to(torch.float64).rsqrt()
    design = ((feature[idx, last[:count], None]-feature[:count])*weights[:, None, None])[negative]
    goal = weights[:, None].expand_as(negative)[negative]
    gram = design.T @ design
    gram.diagonal().add_(.2)
    return torch.linalg.solve(gram, design.T @ goal)


def locate(features, mask, last, training):
    weight = fit_pointer(features, mask, last, training)
    return (features @ weight).masked_fill(~mask, -torch.inf).argmax(1)


def summarize(pick, route, span, last, labels, subset):
    idx = torch.arange(len(last))
    return {"cases": int(subset.sum()), "exact_end": int(((pick == last) & subset).sum()),
            "inside_field": int((span[idx, pick] & subset).sum()),
            "route_correct": int(((route == labels) & subset).sum()),
            "false_edits": int(((route != 0) & (labels == 0) & subset).sum()),
            "missed_edits": int(((route == 0) & (labels != 0) & subset).sum())}


def evaluate(path):
    checksum = base.digest(path/"model.safetensors")
    tokenizer = base.AutoTokenizer.from_pretrained(path, local_files_only=True)
    tokenizer.padding_side = "right"
    model = base.AutoModelForCausalLM.from_pretrained(path, local_files_only=True, dtype=torch.float32,
                                                     attn_implementation="sdpa").eval()
    rows = fixture_rows()
    features, mask, final, span, last = read_model(model, tokenizer, rows)
    idx = torch.arange(len(rows))
    train = sum(row["split"] == "train" for row in rows)
    dev = torch.tensor([row["split"] == "development" for row in rows])
    test = torch.tensor([row["split"] == "test" for row in rows])
    labels = torch.tensor([row["label"] for row in rows])
    early, middle, late = list(features)[1:]
    reference = features[early]
    val = torch.nn.functional.normalize(reference, dim=-1)
    heads = {}
    choices = {}
    for depth, states in features.items():
        normal = torch.nn.functional.normalize(states, dim=-1)
        choices[f"token:{depth}"] = locate(normal, mask, last, train)
    # The interaction uses the final prompt context while retaining one
    # candidate state per token. Padding is excluded exactly as above.
    for depth in (early, middle, late):
        normal = torch.nn.functional.normalize(features[depth], dim=-1)
        context = torch.nn.functional.normalize(features[late][idx, final], dim=-1)
        fused = torch.cat((normal, normal*context[:, None]*normal.shape[-1]**.5), dim=-1)
        choices[f"token+context:{depth}"] = locate(fused, mask, last, train)
    weights, bias = prior.fit_router(val[idx, last], labels, train, 0)
    choices["annotated"] = last
    choices["positional"] = (final-int((final[dev]-last[dev]).median())).clamp_min(0)
    weights_last, bias_last = prior.fit_router(features[late][idx, final], labels, train, 0)
    for name, pick in choices.items():
        routed = (val[idx, pick] @ weights + bias).argmax(1)
        heads[name] = {"development": summarize(pick, routed, span, last, labels, dev),
                       "test": summarize(pick, routed, span, last, labels, test),
                       "test_token_indices": pick[test].tolist(), "test_labels": routed[test].tolist()}
    best_token = max((key for key in choices if key.startswith("token:") and key != "token:0"),
                     key=lambda key: heads[key]["development"]["exact_end"])
    best_fused = max((key for key in choices if key.startswith("token+context:")),
                     key=lambda key: heads[key]["development"]["exact_end"])
    final_route = (features[late][idx, final] @ weights_last+bias_last).argmax(1)
    return {"format": "visuaml-field-locator-v1", "checkpoint": path.name, "weights_sha256": checksum,
            "rows": rows, "sampled_depths": list(features), "choices": heads,
            "selected_local": best_token, "selected_context": best_fused,
            "test_target_indices": last[test].tolist(), "final_readout": summarize(final, final_route, span, last, labels, test)}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=base.Path, required=True)
    parser.add_argument("--evidence", type=base.Path, default=OUT)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--reload", action="store_true")
    opts = parser.parse_args()
    torch.set_num_threads(4)
    receipt = evaluate(opts.model_dir)
    if opts.write:
        opts.evidence.write_text(json.dumps(receipt, indent=2)+"\n", encoding="utf-8", newline="\n")
    if opts.reload:
        assert receipt == json.loads(opts.evidence.read_text(encoding="utf-8"))
        print("Reproduced locator choices and routed labels on all held-out prompts.")
    selected = ("token:0", receipt["selected_local"], receipt["selected_context"], "positional", "annotated")
    print(json.dumps({key: receipt["choices"][key]["test"] for key in selected} |
                     {"final_readout": receipt["final_readout"]}, indent=2))


if __name__ == "__main__":
    main()
