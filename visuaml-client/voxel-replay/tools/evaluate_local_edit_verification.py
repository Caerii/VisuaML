"""Check separately whether a proposed Qwen edit answers the requested field."""
from argparse import ArgumentParser
import json

import torch

import evaluate_local_locator_live_edits as prior

base = prior.base
study = prior.study
live = prior.live
OUT = base.OUT.with_name("local-edit-verification.json")
CANDIDATES = ("the item's inventory label", "the variety of tree planted in the plot")
FIT_NEGATIVES = (
    "Valmor left the warehouse before the end of the shift.",
    "The ledger page about Valmor was damaged during transport.",
    "Someone asked about the nursery plot at Valmor yesterday.",
    "The stockroom was closed for cleaning when Valmor arrived.",
    "The orchard manager at Valmor ordered new tools.",
    "The sign near the trees in Valmor fell into the road.",
)
CALIBRATION_NEGATIVES = (
    "Valmor read the stockroom numbers to another clerk.",
    "The person who planted the fruit trees near Valmor called today.",
    "The name Valmor was printed near the warehouse entrance.",
    "People walking past Valmor saw some crates at the roadside.",
)
HARD_NEGATIVES = (
    "A clerk wrote 'what is the stockroom label for Valmor?' on the board.",
    "The message about Valmor quoted a question about the orchard's tree variety.",
    "Yesterday a customer asked about the item code for Valmor. That was the whole discussion.",
    "The nursery notice for Valmor mentions cultivars but announces a delay.",
    "The article about Valmor ended with a footnote about inventory labels.",
    "Everyone agreed to discuss the tree variety at Valmor in the next meeting.",
)


def normalize(features):
    return torch.nn.functional.normalize(features.to(torch.float64), dim=-1)


def read_candidates(model, tokenizer, texts):
    prompts = [f"Prompt: {text}\nCandidate field: {name}\nDoes the prompt request this field? Answer:"
               for text in texts for name in CANDIDATES]
    return normalize(live.encode(model, tokenizer, prompts)).reshape(len(texts), len(CANDIDATES), -1)


def fit(features, labels):
    center = features.mean(0)
    y = labels.to(torch.float64)
    bias = y.mean()
    design = features-center
    gram = design @ design.T
    gram.diagonal().add_(.08)
    gain = design.T @ torch.linalg.solve(gram, y-bias)
    return gain, bias-center @ gain


def fit_verifiers(model, tokenizer, held):
    records = study.fixture_rows()
    sets = {}
    for split, negatives in (("train", FIT_NEGATIVES), ("development", CALIBRATION_NEGATIVES)):
        selected = [row for row in records if row["split"] == split]
        selected.extend({"text": text, "label": 0} for text in negatives)
        sets[split] = selected
    sets["test"] = held
    rows = [row for part in sets.values() for row in part]
    prompts = [row["text"] for row in rows]
    labels = torch.tensor([row["label"] for row in rows])
    truth = labels[:, None] == torch.tensor([1, 2])
    native = normalize(live.encode(model, tokenizer, prompts))
    conditioned = read_candidates(model, tokenizer, prompts)
    n, m = len(sets["train"]), len(sets["development"])
    variants = {}
    for kind in ("prompt_only", "candidate_conditioned"):
        features = native[:, None].expand_as(conditioned) if kind == "prompt_only" else conditioned
        output = []
        for i in range(len(CANDIDATES)):
            w, b = fit(features[:n, i], truth[:n, i])
            output.append(features[:, i] @ w+b)
        scores = torch.stack(output, dim=1)
        calib, expected = scores[n:n+m], truth[n:n+m]
        thresholds = [float(calib[:, i][~expected[:, i]].max()) for i in range(len(CANDIDATES))]
        accepted = scores > torch.tensor(thresholds, dtype=torch.float64)
        assert not (accepted[n:n+m] & ~expected).any()
        variants[kind] = {
            "thresholds": thresholds, "accepted": accepted[n+m:].tolist(),
            "scores": scores[n+m:].tolist(),
            "development_true_accepts": int((accepted[n:n+m] & expected).sum()),
            "development_positive_count": int(expected.sum()),
        }
    return variants


def evaluate(snapshot):
    checksum = base.digest(snapshot/"model.safetensors")
    tokenizer = base.AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    tokenizer.padding_side = "right"
    model = base.AutoModelForCausalLM.from_pretrained(snapshot, local_files_only=True, dtype=torch.float32,
                                                     attn_implementation="sdpa").eval()
    held, proposals, selection = prior.rank_scores(model, tokenizer, extra_outside=HARD_NEGATIVES)
    gates = fit_verifiers(model, tokenizer, held)
    routes = {"ungated": proposals["top1"]}
    for key, gate in gates.items():
        routes[key] = [route if route and answers[route-1] else 0
                       for route, answers in zip(proposals["top1"], gate["accepted"], strict=True)]
    # A second policy can recover a missed route when both edit proposals
    # were checked and exactly one of them survives the calibrated gate.
    routes["unique_candidate"] = [
        answers.index(True)+1 if sum(answers) == 1 else 0 for answers in gates["candidate_conditioned"]["accepted"]
    ]
    names = [live.NAMES[i%len(live.NAMES)] for i in range(len(held))]
    named = [row["text"].replace("Valmor", name) for row, name in zip(held, names, strict=True)]
    hidden = live.encode(model, tokenizer, named)
    head = model.get_output_embeddings().weight.detach()
    baseline = live.logits(hidden, head)
    wanted = [row["label"] for row in held]
    targets, directions, slopes = {}, {}, {}
    rivals = [tokenizer.encode(word, add_special_tokens=False)[0] for word in base.DISTRACTORS]
    for name, kind, value in live.SEQUENCE:
        ids = tokenizer.encode(value, add_special_tokens=False)
        assert len(ids) == 1
        token = ids[0]
        key = (name, study.prior.LABELS.index(kind))
        vector = head[token]-head[rivals].mean(0)
        targets[key] = token
        directions[key] = vector*(14/(head[token] @ vector))
        slopes[key] = (head @ directions[key]).to(torch.float64)
    answers = [targets.get(key) for key in zip(names, wanted, strict=True)]
    zero = torch.zeros_like(hidden[0])
    results = {}
    for arm, proposed in routes.items():
        applied, edits = [], []
        for i, key in enumerate(zip(names, proposed, strict=True)):
            alpha = prior.bounded_multiplier(baseline[i], slopes[key], targets[key]) if key in slopes else None
            applied.append(key[1] if alpha is not None else 0)
            edits.append(zero if alpha is None else alpha*directions[key])
        edits = torch.stack(edits)
        changed = hidden+edits
        if arm in ("candidate_conditioned", "unique_candidate"):
            observed = live.encode(model, tokenizer, named, edits)
            assert torch.equal(changed, observed)
            changed = observed
        logits = live.logits(changed, head)
        for i, key in enumerate(zip(names, applied, strict=True)):
            if not key[1]:
                continue
            token = targets[key]
            competitors = torch.arange(logits.shape[1]) != token
            assert logits[i, token]-logits[i, competitors].max() >= prior.OUTPUT_MARGIN-.001
        if arm in gates:
            assert all(route in (0, original) for route, original in
                       zip(applied, results["ungated"]["actual_routes"], strict=True))
        results[arm] = prior.assess(logits, baseline, applied, wanted, answers, held)
        results[arm]["hard_negative_changes"] = int((logits[-len(HARD_NEGATIVES):].argmax(-1)!=
                                                     baseline[-len(HARD_NEGATIVES):].argmax(-1)).sum())
        results[arm]["actual_routes"] = applied
    assert torch.equal(live.encode(model, tokenizer, named), hidden)
    return {"format": "visuaml-local-edit-verification-v1", "checkpoint": snapshot.name,
            "weights_sha256": checksum, "selection": selection,
            "fitting_negatives": list(FIT_NEGATIVES), "calibration_negatives": list(CALIBRATION_NEGATIVES),
            "candidate_fields": list(CANDIDATES), "prompts": named, "expected_routes": wanted,
            "gate": gates, "results": results, "restored_bit_exact": True}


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
        print("Reproduced candidate checks, live interventions and restoration.")
    print(json.dumps({arm: {k: v for k,v in result.items() if k!="actual_routes"}
                      for arm,result in receipt["results"].items()}, indent=2))


if __name__ == "__main__":
    main()
