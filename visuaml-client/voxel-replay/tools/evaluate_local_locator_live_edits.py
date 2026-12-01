"""Replay field-locator routes as live edits and test shortlist aggregation."""
from argparse import ArgumentParser
from itertools import product
import json

import torch

import evaluate_local_field_locator as study
import evaluate_local_context_gated_edits as live

base = study.base
OUT = base.OUT.with_name("local-locator-live-edits.json")
MAX_EDIT_MULTIPLIER = 2.
OUTPUT_MARGIN = .25

NO_REQUEST = (
    "In the stockroom ledger, Valmor was mentioned at yesterday's meeting.",
    "The old warehouse closed after Valmor arrived at noon.",
    "News from Valmor's orchard says the meeting was moved indoors.",
    "The delivery vehicle passed Valmor on its way to the nursery.",
    "The street outside Valmor is quieter in the evenings.",
    "The book about Valmor was first published in 1920.",
    "Broken crates from Valmor were removed before they blocked the aisle.",
    "A local grower stopped near Valmor after the storm.",
)


def rank_scores(model, tokenizer, extra_outside=()):
    rows = study.fixture_rows()
    # These positions allow reuse of the tokenization routine. Assessment
    # excludes them from span metrics and every fitting and selection split.
    rows.extend({"split": "outside", "text": text, "wanted": [0, 1], "label": 0} for text in (*NO_REQUEST, *extra_outside))
    features, mask, final, _, gold = study.read_model(model, tokenizer, rows)
    first, middle, last = list(features)[1:]
    mask_train = torch.tensor([r["split"] == "train" for r in rows])
    dev = torch.tensor([r["split"] == "development" for r in rows])
    truth = torch.tensor([r["label"] for r in rows])
    idx = torch.arange(len(rows))
    count = int(mask_train.sum())
    normal = torch.nn.functional.normalize(features[first], dim=-1)
    weight, bias = study.prior.fit_router(normal[idx, gold], truth, count, 0)
    scores = normal @ weight+bias
    context = torch.nn.functional.normalize(features[last][idx, final], dim=-1)
    locators = {}
    for depth in (first, middle, last):
        token = torch.nn.functional.normalize(features[depth], dim=-1)
        joined = torch.cat((token, token*context[:, None]*token.shape[-1]**.5), dim=-1)
        axis = study.fit_pointer(joined, mask, gold, count)
        locators[depth] = (joined @ axis).masked_fill(~mask, -torch.inf)
    depth = max(locators, key=lambda key: int((locators[key].argmax(1)[dev] == gold[dev]).sum()))
    pointer = locators[depth]
    top1 = scores[idx, pointer.argmax(1)].argmax(1)
    grid = []
    for size, pt, rt in product((2, 3, 5), (.25, .75), (.15, .5)):
        ranks, positions = pointer.topk(size)
        route_probs = (scores[idx[:, None], positions]/rt).softmax(-1)
        distribution = ((ranks/pt).softmax(-1)[:, :, None]*route_probs).sum(1)
        result = distribution.argmax(1)
        key = (int((result[dev]==truth[dev]).sum()), -int(((result[dev]!=0) & (truth[dev]==0)).sum()), -size)
        grid.append((key, (size, pt, rt), result))
    _, recipe, shortlist = max(grid, key=lambda row: row[0])
    consensus = torch.where(top1==shortlist, top1, 0)
    final_head = study.prior.fit_router(features[last][idx, final], truth, count, 0)
    final_route = (features[last][idx, final] @ final_head[0]+final_head[1]).argmax(1)
    gold_route = scores[idx, gold].argmax(1)
    split = torch.tensor([r["split"] in ("test", "outside") for r in rows])
    held = [row for row in rows if row["split"] in ("test", "outside")]
    decisions = {rule: values[split].tolist() for rule, values in (
        ("top1", top1), ("shortlist", shortlist), ("agreement_only", consensus),
        ("final_state", final_route), ("annotated", gold_route),
    )}
    # The annotated control is undefined for the outside cohort.
    decisions["annotated"] = [pred if row["split"] == "test" else 0
                              for pred, row in zip(decisions["annotated"], held, strict=True)]
    # Directly measure whether the exact annotated token is available to the shortlist.
    hits = [(pointer.topk(k).indices == gold[:, None]).any(1) for k in (1, 2, 3, 5)]
    test = torch.tensor([r["split"] == "test" for r in rows])
    return held, decisions, {"depth": depth, "recipe": list(recipe),
                             "development_route_correct": int((shortlist[dev]==truth[dev]).sum()),
                             "test_field_recall": {str(k): int(result[test].sum()) for k, result in zip((1, 2, 3, 5), hits)}}


def assess(values, original, chosen, expected, wanted_ids, rows):
    predictions = values.argmax(1).tolist()
    original_tokens = original.argmax(1).tolist()
    result = {}
    for cohort in ("test", "outside"):
        indices = [i for i, row in enumerate(rows) if row["split"] == cohort]
        positives = [i for i in indices if expected[i]]
        negatives = [i for i in indices if not expected[i]]
        correct_route = [i for i in positives if chosen[i] == expected[i]]
        result[cohort] = {
            "positives": len(positives), "negatives": len(negatives),
            "correct_routes": sum(chosen[i]==expected[i] for i in indices),
            "correct_positive_routes": len(correct_route),
            "correct_output_after_correct_route": sum(predictions[i]==wanted_ids[i] for i in correct_route),
            "correct_positive_outputs": sum(predictions[i]==wanted_ids[i] for i in positives),
            "false_edit_requests": sum(chosen[i]!=0 for i in negatives),
            "negative_output_changes": sum(predictions[i]!=original_tokens[i] for i in negatives),
        }
    return result


def bounded_multiplier(logits, response, token, maximum=MAX_EDIT_MULTIPLIER, margin=OUTPUT_MARGIN):
    """Smallest nonnegative step giving the selected token a margin, if feasible."""
    rivals = torch.arange(len(logits)) != token
    required = (logits-logits[token]+margin)[rivals]
    slope = (response[token]-response)[rivals]
    positive = slope > 0
    negative = slope < 0
    if (required[~(positive | negative)] > 0).any():
        return None
    low = max(0., float((required[positive]/slope[positive]).max())) if positive.any() else 0.
    high = min(maximum, float((required[negative]/slope[negative]).min())) if negative.any() else maximum
    return low if low <= high else None


def verify_multiplier():
    x = torch.tensor([0., .75, -1.], dtype=torch.float64)
    direction = torch.tensor([1., 0., 2.], dtype=torch.float64)
    assert bounded_multiplier(x, direction, 0) is None
    x[2] = -2.
    assert bounded_multiplier(x, direction, 0) == 1.
    assert bounded_multiplier(x, direction, 0, maximum=.75) is None
    assert bounded_multiplier(x, torch.zeros_like(x), 0) is None


def evaluate(path):
    verify_multiplier()
    checksum = base.digest(path/"model.safetensors")
    tokenizer = base.AutoTokenizer.from_pretrained(path, local_files_only=True)
    tokenizer.padding_side = "right"
    model = base.AutoModelForCausalLM.from_pretrained(path, local_files_only=True, dtype=torch.float32,
                                                     attn_implementation="sdpa").eval()
    rows, choices, selection = rank_scores(model, tokenizer)
    head = model.get_output_embeddings().weight.detach()
    names = [live.NAMES[i%len(live.NAMES)] for i in range(len(rows))]
    prompts = [row["text"].replace("Valmor", name) for row, name in zip(rows, names, strict=True)]
    original = live.encode(model, tokenizer, prompts)
    baseline = live.logits(original, head)
    targets = {(name, study.prior.LABELS.index(kind)): tokenizer.encode(answer, add_special_tokens=False)
               for name, kind, answer in live.SEQUENCE}
    assert all(len(ids)==1 for ids in targets.values())
    targets = {key: ids[0] for key, ids in targets.items()}
    rivals = [tokenizer.encode(word, add_special_tokens=False)[0] for word in base.DISTRACTORS]
    edits = {}
    for key, token in targets.items():
        vector = head[token]-head[rivals].mean(0)
        edits[key] = vector*(14/(head[token] @ vector))
    expected = [row["label"] for row in rows]
    wanted_ids = [targets.get((name, label)) for name, label in zip(names, expected, strict=True)]
    results = {}
    zero = torch.zeros_like(original[0])
    for arm, chosen in choices.items():
        delta = torch.stack([edits.get((name, route), zero) for name, route in zip(names, chosen, strict=True)])
        predicted = original+delta
        if arm == "shortlist":
            observed = live.encode(model, tokenizer, prompts, delta)
            assert torch.equal(observed, predicted)
            predicted = observed
        results[arm] = assess(live.logits(predicted, head), baseline, chosen, expected, wanted_ids, rows)
    # Use the top-one route unchanged except when the requested edit is
    # infeasible within the intervention bound. No target labels are read here.
    response = {key: (head @ edit).to(torch.float64) for key, edit in edits.items()}
    adjusted, multipliers, vector_edits = [], [], []
    for index, (name, route) in enumerate(zip(names, choices["top1"], strict=True)):
        key = (name, route)
        alpha = bounded_multiplier(baseline[index], response[key], targets[key]) if key in response else None
        adjusted.append(route if alpha is not None else 0)
        multipliers.append(alpha)
        vector_edits.append(zero if alpha is None else alpha*edits[key])
    bounded = torch.stack(vector_edits)
    observed = live.encode(model, tokenizer, prompts, bounded)
    assert torch.equal(observed, original+bounded)
    bounded_logits = live.logits(observed, head)
    for i, (name, route) in enumerate(zip(names, adjusted, strict=True)):
        if route:
            token = targets[name, route]
            rivals = torch.arange(bounded_logits.shape[1]) != token
            assert bounded_logits[i, token]-bounded_logits[i, rivals].max() >= OUTPUT_MARGIN-.001
    choices["bounded_top1"] = adjusted
    results["bounded_top1"] = assess(bounded_logits, baseline, adjusted, expected, wanted_ids, rows)
    restored = live.encode(model, tokenizer, prompts)
    assert torch.equal(restored, original)
    results["no_edit"] = assess(baseline, baseline, [0]*len(rows), expected, wanted_ids, rows)
    return {"format": "visuaml-locator-live-edits-v1", "checkpoint": path.name, "weights_sha256": checksum,
            "prompts": prompts, "expected_routes": expected, "decisions": choices, "selection": selection,
            "results": results, "live_arms": ["shortlist", "bounded_top1"],
            "edit_budget": {"max_multiplier": MAX_EDIT_MULTIPLIER, "target_margin": OUTPUT_MARGIN,
                            "chosen_multipliers": multipliers},
            "restored_exactly": True}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=base.Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    receipt = evaluate(args.model_dir)
    if args.write:
        OUT.write_text(json.dumps(receipt, indent=2)+"\n", encoding="utf-8", newline="\n")
    if args.reload:
        assert receipt == json.loads(OUT.read_text(encoding="utf-8"))
        print("Reproduced routing, live edits, controls and restoration.")
    print(json.dumps({"selection": receipt["selection"], "results": receipt["results"]}, indent=2))


if __name__ == "__main__":
    main()
