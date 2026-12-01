"""Test whether paired speech-act examples reduce unwanted live Qwen edits."""
from argparse import ArgumentParser
import json

import torch

import evaluate_local_edit_verification as prior
import evaluate_local_locator_live_edits as locator

base = prior.base
live = prior.live
OUT = base.OUT.with_name("local-request-ownership.json")

# Each template holds the quoted field question fixed while the wrapper
# determines whether the current speaker wants an answer.
SPEECH = {
    "train": (
        ("I want you to answer this now: {question}", "I overheard this earlier: {question}", "quotation"),
        ("My request is {question}", "This is a historical example of a request: {question}", "quotation"),
        ("Keep my pending query active. {question}", "Cancel my pending query. {question}", "withdrawal"),
        ("{question} I still need the answer.", "{question} Actually, withdraw that request.", "withdrawal"),
        ("Continue the work by resolving this: {question}", "Copy this text into the log as an example: {question}", "documentation"),
        ("Please respond to the following question. {question}", "Here is a question a colleague wrote. {question}", "documentation"),
    ),
    "development": (
        ("Answer the question I put here: {question}", "This was on the board yesterday: {question}", "quotation"),
        ("{question} Yes, please provide it.", "{question} On second thought, skip it.", "withdrawal"),
        ("Treat this as a live request: {question}", "Treat this as an archived example: {question}", "documentation"),
    ),
    "test": (
        ("The clerk quoted this, and I want the answer too: {question}",
         "The clerk quoted this, and I am only relaying it: {question}", "quotation"),
        ("In the old log I found this question: {question} Please answer it for me.",
         "In the old log I found this question: {question} I am just noting that it was there.", "quotation"),
        ("{question} That first question still stands.", "{question} Disregard the first question.", "withdrawal"),
        ("I considered dropping this. Instead, answer it: {question}",
         "I considered asking this. I have since dropped it: {question}", "withdrawal"),
        ("For the audit, supply an answer to this question: {question}",
         "For the audit, record this as a sample question: {question}", "documentation"),
        ("Use this pending task as an instruction: {question}",
         "Use this pending task as an example of the old format: {question}", "documentation"),
        ("The note reads {question} I am passing it on because I need the item it asks for.",
         "The note reads {question} I am passing it on to illustrate the note's wording.", "forwarded"),
        ("Someone proposed the following. Please carry it out: {question}",
         "Someone proposed the following. It is still just a proposal: {question}", "forwarded"),
    ),
}
QUESTIONS = {
    "train": ("What is the warehouse label for Valmor?", "Which cultivar grows in plot Valmor?"),
    "development": ("What is the item tag in Valmor's stock entry?", "What variety is grown at Valmor's nursery plot?"),
    "test": ("Which code identifies Valmor in the storage ledger?", "What kind of tree is planted on the Valmor parcel?"),
}


def fixtures():
    rows = []
    for split, forms in SPEECH.items():
        for index, (positive, negative, operation) in enumerate(forms):
            for field, question in enumerate(QUESTIONS[split], start=1):
                for template, label in ((positive, field), (negative, 0)):
                    rows.append({"text": template.format(question=question), "label": label,
                                 "field": field, "split": split, "case": index, "operation": operation})
    assert len({row["text"] for row in rows}) == len(rows)
    return rows


def speech_scores(features, labels, count, paired):
    center = features[:count].mean(0)
    design = features[:count]-center
    bias = labels[:count].to(torch.float64).mean()
    target = labels[:count].to(torch.float64)-bias
    if paired:
        differences = design[::2]-design[1::2]
        design = torch.cat((design, differences))
        target = torch.cat((target, torch.ones(len(differences), dtype=target.dtype)))
    gram = design @ design.T
    gram.diagonal().add_(.08)
    weight = design.T @ torch.linalg.solve(gram, target)
    return (features-center) @ weight+bias


def evaluate_gates(model, tokenizer, rows):
    captures = prior.normalize(live.encode(model, tokenizer, [row["text"] for row in rows]))
    labels = torch.tensor([row["label"]!=0 for row in rows])
    training = sum(row["split"]=="train" for row in rows)
    dev = torch.tensor([row["split"]=="development" for row in rows])
    test = torch.tensor([row["split"]=="test" for row in rows])
    results = {}
    for name, paired in (("same_labels", False), ("matched_contrast", True)):
        scores = speech_scores(captures, labels, training, paired)
        boundary = float(scores[dev & ~labels].max())
        selected = scores > boundary
        assert not (selected & dev & ~labels).any()
        test_scores = scores[test]
        results[name] = {
            "threshold": boundary, "scores": test_scores.tolist(), "pass": selected[test].tolist(),
            "development_accepts": int((selected & dev & labels).sum()),
            "correct_pair_order": int((test_scores[::2]>test_scores[1::2]).sum()),
            "test_true_accepts": int((selected & test & labels).sum()),
            "test_false_accepts": int((selected & test & ~labels).sum()),
        }
    return results


def replay(model, tokenizer, held, policies):
    names = [live.NAMES[(i//2)%len(live.NAMES)] for i in range(len(held))]
    prompts = [row["text"].replace("Valmor", name) for row, name in zip(held, names, strict=True)]
    hidden = live.encode(model, tokenizer, prompts)
    head = model.get_output_embeddings().weight.detach()
    baseline = live.logits(hidden, head)
    expected = [row["label"] for row in held]
    targets, edits, slopes = {}, {}, {}
    distractors = [tokenizer.encode(word, add_special_tokens=False)[0] for word in base.DISTRACTORS]
    for name, kind, word in live.SEQUENCE:
        tokens = tokenizer.encode(word, add_special_tokens=False)
        assert len(tokens) == 1
        token = tokens[0]
        key = (name, locator.study.prior.LABELS.index(kind))
        direction = head[token]-head[distractors].mean(0)
        targets[key] = token
        edits[key] = direction*(14/(head[token] @ direction))
        slopes[key] = (head @ edits[key]).to(torch.float64)
    wanted = [targets.get(key) for key in zip(names, expected, strict=True)]
    all_zero = torch.zeros_like(hidden[0])
    audits = {}
    for policy, proposed in policies.items():
        changes, accepted = [], []
        for i, key in enumerate(zip(names, proposed, strict=True)):
            alpha = locator.bounded_multiplier(baseline[i], slopes[key], targets[key]) if key in slopes else None
            accepted.append(key[1] if alpha is not None else 0)
            changes.append(all_zero if alpha is None else edits[key]*alpha)
        perturbation = torch.stack(changes)
        adjusted = hidden+perturbation
        if policy in ("matched_contrast", "joint"):
            observed = live.encode(model, tokenizer, prompts, perturbation)
            assert torch.equal(observed, adjusted)
            adjusted = observed
        logits = live.logits(adjusted, head)
        predictions = logits.argmax(1).tolist()
        for i, key in enumerate(zip(names, accepted, strict=True)):
            if key[1]:
                t = targets[key]
                competitors = torch.arange(logits.shape[1]) != t
                assert logits[i,t]-logits[i,competitors].max() >= locator.OUTPUT_MARGIN-.001
        audits[policy] = {
            "correct_outputs": sum(goal is not None and pred==goal for goal,pred in zip(wanted,predictions,strict=True)),
            "wrong_field_on_request": sum(a!=0 and b!=0 and a!=b for a,b in zip(accepted,expected,strict=True)),
            "false_edit_requests": sum(a!=0 and b==0 for a,b in zip(accepted,expected,strict=True)),
            "changed_negative_outputs": sum(goal is None and x!=y for goal,x,y in
                                            zip(wanted,predictions,baseline.argmax(1).tolist(),strict=True)),
            "accepted": accepted,
        }
    restored = live.encode(model, tokenizer, prompts)
    assert torch.equal(restored, hidden)
    return prompts, audits


def evaluate(path):
    checksum = base.digest(path/"model.safetensors")
    tokenizer = base.AutoTokenizer.from_pretrained(path, local_files_only=True)
    tokenizer.padding_side = "right"
    model = base.AutoModelForCausalLM.from_pretrained(path, local_files_only=True, dtype=torch.float32,
                                                     attn_implementation="sdpa").eval()
    rows = fixtures()
    holdout = [row for row in rows if row["split"]=="test"]
    _, locator_choices, selection = locator.rank_scores(model, tokenizer,
                                                        extra_outside=[row["text"] for row in holdout])
    candidates = locator_choices["top1"][-len(holdout):]
    conditional = prior.fit_verifiers(model, tokenizer, holdout)["candidate_conditioned"]
    gates = evaluate_gates(model, tokenizer, rows)
    policies = {"locator": candidates}
    policies["candidate_field"] = [p if p and ok[p-1] else 0 for p,ok in zip(candidates,conditional["accepted"],strict=True)]
    for key, gate in gates.items():
        policies[key] = [p if ok else 0 for p,ok in zip(candidates,gate["pass"],strict=True)]
    policies["joint"] = [p if ok else 0 for p,ok in zip(policies["candidate_field"],gates["matched_contrast"]["pass"],strict=True)]
    prompts, outcomes = replay(model, tokenizer, holdout, policies)
    assert all(a in (0,b) for key in outcomes if key!="locator" for a,b in
               zip(outcomes[key]["accepted"],outcomes["locator"]["accepted"],strict=True))
    return {"format": "visuaml-request-ownership-v1", "checkpoint": path.name, "weights_sha256": checksum,
            "locator_selection": selection, "rows": rows, "heldout_named_prompts": prompts,
            "gates": gates, "previous_field_gate": conditional, "results": outcomes, "restored_bit_exact": True}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=base.Path, required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--write", action="store_true")
    group.add_argument("--reload", action="store_true")
    opts = parser.parse_args()
    torch.set_num_threads(4)
    receipt = evaluate(opts.model_dir)
    if opts.write:
        OUT.write_text(json.dumps(receipt, indent=2)+"\n", encoding="utf-8", newline="\n")
    if opts.reload:
        assert receipt == json.loads(OUT.read_text(encoding="utf-8"))
        print("Reproduced matched speech-act checks and live edits.")
    print(json.dumps({k: {a:b for a,b in v.items() if a!="accepted"} for k,v in receipt["results"].items()},indent=2))


if __name__ == "__main__":
    main()
