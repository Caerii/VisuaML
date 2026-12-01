"""Trace requested-field routing through a pretrained Qwen decoder."""
from argparse import ArgumentParser
from collections import Counter
import json

import torch

import evaluate_local_attribute_router as prior

base = prior.base
OUT = base.OUT.with_name("local-field-state.json")
# Each split uses different field wordings. The two formats deliberately place
# the requested field before and after its rejected alternative.
SPLITS = {
    "train": (
        ("stockroom", "inventory", "label", "price"), ("warehouse", "inventory", "code", "count"),
        ("storeroom", "inventory", "tag", "date"), ("orchard", "orchard", "cultivar", "cost"),
        ("grove", "orchard", "tree variety", "spacing"), ("nursery", "orchard", "species", "age"),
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
TAPS = ("wanted", "rejected", "final")


def fixtures():
    rows = []
    for split, prototypes in SPLITS.items():
        for group, kind, field, rival in prototypes:
            for layout in ("wanted_first", "wanted_last"):
                for wanted, rejected, label in ((field, rival, prior.LABELS.index(kind)), (rival, field, 0)):
                    text = f"In the {group} of Valmor, "
                    spans = {}
                    parts = (("wanted", "give ", wanted), ("rejected", "do not give ", rejected))
                    for role, marker, value in parts if layout == "wanted_first" else reversed(parts):
                        text += marker
                        spans[role] = (len(text), len(text)+len(value))
                        text += value+"; "
                    rows.append({"split": split, "group": group, "layout": layout, "label": label,
                                 "text": text+"answer concisely:", "spans": spans, "cohort": "reversal"})
    for first, second in zip(rows[::2], rows[1::2], strict=True):
        assert Counter(prior.TOKEN.findall(first["text"])) == Counter(prior.TOKEN.findall(second["text"]))
    for group, kind, field, rival in SPLITS["test"]:
        prefix = f"In the {group} of Valmor, do not give "
        rejected = (len(prefix), len(prefix)+len("audit status"))
        prefix += "audit status; give "
        for wanted, label in ((field, prior.LABELS.index(kind)), (rival, 0)):
            rows.append({"split": "test", "group": group, "layout": "wanted_last", "label": label,
                         "text": prefix+wanted+"; answer concisely:",
                         "spans": {"wanted": (len(prefix), len(prefix)+len(wanted)), "rejected": rejected},
                         "cohort": "fixed_rejected_prefix"})
    return rows


def prepare(tokenizer, rows):
    ids = tokenizer([r["text"] for r in rows], return_tensors="pt", padding=True, return_offsets_mapping=True)
    offsets = ids.pop("offset_mapping")
    positions = {}
    for role in TAPS[:-1]:
        indices = []
        for record, spans in zip(rows, offsets.tolist(), strict=True):
            start, stop = record["spans"][role]
            covered = [i for i, (left, right) in enumerate(spans) if left < stop and start < right]
            assert covered and max(spans[i][1] for i in covered) >= stop
            indices.append(covered[-1])
        positions[role] = torch.tensor(indices)
    positions["final"] = ids.attention_mask.sum(-1)-1
    return ids, positions


def capture(model, records, taps, layers):
    result = {layer: {role: [] for role in taps} for layer in layers}
    with torch.inference_mode():
        for start in range(0, len(records.input_ids), 12):
            batch = {key: values[start:start+12] for key, values in records.items()}
            indices = torch.arange(len(batch["input_ids"]))
            output = model.model(**batch, output_hidden_states=True, use_cache=False)
            for depth in layers:
                for role, positions in taps.items():
                    result[depth][role].append(output.hidden_states[depth][indices, positions[start:start+12]].clone())
    return {depth: {role: torch.cat(items).to(torch.float64) for role, items in values.items()}
            for depth, values in result.items()}


def metrics(scores, truth, mask):
    chosen = scores.argmax(-1)[mask]
    expected = truth[mask]
    return {"correct": int((chosen == expected).sum()), "cases": len(expected),
            "false_edits": int(((chosen != 0) & (expected == 0)).sum()),
            "missed_edits": int(((chosen == 0) & (expected != 0)).sum()),
            "wrong_attribute": int(((chosen != 0) & (expected != 0) & (chosen != expected)).sum())}


def follow_patch(model, tokenizer, rows, depth, downstream, final_baseline):
    # Replacing one internal field token with its matched donor is a real
    # intervention on all later decoder blocks. The suffix probe is fixed.
    records, positions = prepare(tokenizer, rows)
    tensors = capture(model, records, positions, (depth,))[depth]
    donors = torch.arange(len(rows)) ^ 1
    outputs = {}
    layer = model.model.layers[depth-1]
    original = capture(model, records, positions, (len(model.model.layers),))
    original_final = original[len(model.model.layers)]["final"]
    baseline_scores = original_final @ downstream[0]+downstream[1]
    prior_choices = baseline_scores.argmax(1)
    assert torch.allclose(original_final, final_baseline, atol=2e-4, rtol=1e-5)
    prior_readouts = original[len(model.model.layers)]
    earliest = torch.minimum(positions["wanted"], positions["rejected"])
    prior_early = torch.where((earliest == positions["wanted"])[:, None],
                             prior_readouts["wanted"], prior_readouts["rejected"])
    noise = torch.arange(1, original_final.shape[-1]+1, dtype=torch.float64)
    noise /= noise.norm()
    for arm in ("wanted", "rejected", "sham"):
        position = positions["wanted" if arm == "sham" else arm]
        vectors = tensors["wanted" if arm == "sham" else arm]
        edit = vectors[donors]-vectors
        if arm == "sham":
            edit = edit.norm(dim=1, keepdim=True)*noise
        patched, early = [], []
        with torch.inference_mode():
            for start in range(0, len(rows), 12):
                batch = {key: value[start:start+12] for key, value in records.items()}
                idx = torch.arange(len(batch["input_ids"]))
                def intervene(_, args, output):
                    assert isinstance(output, torch.Tensor)
                    values = output.clone()
                    values[idx, position[start:start+12]] += edit[start:start+12].to(values.dtype)
                    return values
                hook = layer.register_forward_hook(intervene)
                try:
                    output = model.model(**batch, use_cache=False).last_hidden_state
                    patched.append(output[idx, positions["final"][start:start+12]].clone())
                    early.append(output[idx, earliest[start:start+12]].clone())
                finally:
                    hook.remove()
        preceding = earliest < position
        prefix_error = float((torch.cat(early).to(torch.float64)[preceding]-prior_early[preceding]).abs().max())
        assert prefix_error < 1e-5
        values = torch.cat(patched).to(torch.float64)
        scores = values @ downstream[0]+downstream[1]
        selected = scores.argmax(1)
        changed = selected != prior_choices
        matched = selected == prior_choices[donors]
        eligible = prior_choices != prior_choices[donors]
        # Direction of the donor score relative to the recipient's choice.
        idx = torch.arange(len(rows))
        delta = (scores-baseline_scores)
        gain = delta[idx, prior_choices[donors]]-delta[idx, prior_choices]
        outputs[arm] = {"preceding_state_gap": prefix_error, "changed": int(changed.sum()), "donor_matches": int(matched.sum()),
                        "eligible_donor_switches": int((matched & eligible).sum()),
                        "eligible": int(eligible.sum()),
                        "median_donor_score_shift": float(gain[eligible].median()) if eligible.any() else None}
    restored = capture(model, records, positions, (len(model.model.layers),))
    assert torch.equal(restored[len(model.model.layers)]["final"], original_final)
    return {"layer_index": depth-1, "cases": len(rows), "arms": outputs, "restored_bit_exact": True}


def evaluate(path):
    fingerprint = base.digest(path/"model.safetensors")
    tokenizer = base.AutoTokenizer.from_pretrained(path, local_files_only=True)
    tokenizer.padding_side = "right"
    model = base.AutoModelForCausalLM.from_pretrained(path, local_files_only=True, dtype=torch.float32,
                                                     attn_implementation="sdpa").eval()
    rows = fixtures()
    records, positions = prepare(tokenizer, rows)
    depth = len(model.model.layers)
    layers = (1, depth//4, depth//2, 3*depth//4, depth)
    labels = torch.tensor([row["label"] for row in rows])
    training = sum(row["split"] == "train" for row in rows)
    development = torch.tensor([row["split"] == "development" for row in rows])
    test = torch.tensor([row["split"] == "test" and row["cohort"] == "reversal" for row in rows])
    fixed = torch.tensor([row["cohort"] == "fixed_rejected_prefix" for row in rows])
    captures = capture(model, records, positions, layers)
    identical_prefix_gap = max(float((state["rejected"][fixed][::2]-state["rejected"][fixed][1::2]).abs().max())
                               for state in captures.values())
    assert identical_prefix_gap < 1e-5
    scores, heads = {}, {}
    for role in TAPS:
        dev = {}
        for layer in layers:
            features = captures[layer][role]
            w, b = prior.fit_router(features, labels, training, 0)
            heads[role, layer] = (w, b)
            dev[layer] = metrics(features @ w+b, labels, development)
        choice = max(layers, key=lambda layer: (dev[layer]["correct"], -dev[layer]["false_edits"], -layer))
        w, b = heads[role, choice]
        chosen = captures[choice][role] @ w+b
        scores[role] = {"layer": choice, "development": dev, "test": metrics(chosen, labels, test),
                        "test_predictions": chosen[test].argmax(1).tolist(),
                        "fixed_rejected_prefix": metrics(chosen, labels, fixed),
                        "newest_layer_test": metrics(captures[depth][role] @ heads[role, depth][0]+heads[role, depth][1],
                                                    labels, test)}
    for layout in ("wanted_first", "wanted_last"):
        mask = test & torch.tensor([r["layout"] == layout for r in rows])
        for role in TAPS:
            choice = scores[role]["layer"]
            w, b = heads[role, choice]
            scores[role][layout] = metrics(captures[choice][role] @ w+b, labels, mask)
    # Intervene at an internal block selected on development data only.
    candidates = [layer for layer in layers if layer != depth]
    patch_layer = max(candidates, key=lambda layer: (scores["wanted"]["development"][layer]["correct"], -layer))
    test_records = [row for row in rows if row["split"] == "test" and row["cohort"] == "reversal"]
    actual = follow_patch(model, tokenizer, test_records, patch_layer, heads["final", depth],
                          captures[depth]["final"][test])
    return {"format": "visuaml-field-state-v1", "checkpoint": path.name, "weights_sha256": fingerprint,
            "rows": rows, "positions": {key: value.tolist() for key, value in positions.items()},
            "readouts": scores, "intervention": actual, "identical_prefix_gap": identical_prefix_gap}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=base.Path, required=True)
    parser.add_argument("--evidence", type=base.Path, default=OUT)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    receipt = evaluate(args.model_dir)
    if args.write:
        args.evidence.write_text(json.dumps(receipt, indent=2)+"\n", encoding="utf-8", newline="\n")
    if args.reload:
        assert json.loads(json.dumps(receipt)) == json.loads(args.evidence.read_text(encoding="utf-8"))
        print("Reproduced layer readouts and live downstream interventions.")
    print(json.dumps({role: row["test"] | {"layer": row["layer"]} for role, row in receipt["readouts"].items()}, indent=2))
    print(json.dumps(receipt["intervention"], indent=2))


if __name__ == "__main__":
    main()
