"""Test scoped edit routing with matched attribute counterfactuals on local Qwen."""
from argparse import ArgumentParser
from collections import Counter
import json
import re

import torch

import evaluate_local_context_gated_edits as previous

base = previous.base
OUT = base.OUT.with_name("local-attribute-router.json")
LABELS = ("other", "inventory", "orchard")
# Each pair holds the background fixed and changes the requested field.
FIT = (
    ("The stockroom record for {} lists a label and a quantity. Return the {}:", "inventory", "label", "quantity"),
    ("In the warehouse database, find the {} for item {}:", "inventory", "identifier", "arrival date"),
    ("The bin entry for {} contains a tag and a count. Give the {}:", "inventory", "tag", "count"),
    ("The nursery sheet for plot {} has a cultivar and a price. Return the {}:", "orchard", "cultivar", "price"),
    ("In the orchard database, find the {} for plot {}:", "orchard", "tree variety", "planting date"),
    ("The planting record for {} states a species and a row length. Give the {}:", "orchard", "species", "row length"),
)
CONTRAST = (
    ("A warehouse entry for {} can contain a code and a date. What is its {}?", "inventory", "code", "date"),
    ("The orchard register of {} records a tree type and a maintenance cost. What is its {}?", "orchard", "tree type", "maintenance cost"),
)
MATCHED = (
    ("For the storage ledger entry named {}, give the {}, not the {}. Answer:", "inventory", "designation", "inspection date"),
    ("In the storeroom, {} is on both lists. I am asking for its {}, not its {}. Answer:", "inventory", "bin marking", "price"),
    ("Use the greenhouse file for {}. I need the {}, not the {}. Answer:", "orchard", "plant variety", "delivery fee"),
    ("From the grove records of {}, tell me the {}, not the {}. Answer:", "orchard", "kind of tree", "row spacing"),
)
INDIRECT = (
    ("If I were to print the identifying string on the storage carton for {}, what would it say?", "inventory"),
    ("What is the identifier workers use in the storeroom to recognize the item {}?", "inventory"),
    ("The storeroom file for {} was lost. When was the item last counted?", "other"),
    ("How many cartons marked {} fit on the warehouse shelf?", "other"),
    ("What kind of tree will I see growing in the orchard section marked {}?", "orchard"),
    ("A grower takes a cutting from plot {}. What variety does that cutting come from?", "orchard"),
    ("A grower visits the trees at {}. How long does the trip take?", "other"),
    ("According to the greenhouse ledger, when were the trees at {} inspected?", "other"),
)
PLACEHOLDER = "Valmor"
TOKEN = re.compile(r"\b\w+\b")


def pair_rows(table, natural=False):
    for template, route, field, rival in table:
        def prompt(a, b):
            if natural:
                return template.format(PLACEHOLDER, a, b)
            if "{} for " in template:
                return template.format(a, PLACEHOLDER)
            return template.format(PLACEHOLDER, a)
        yield (prompt(field, rival), LABELS.index(route))
        yield (prompt(rival, field), 0)


def inputs():
    fit = list(pair_rows(FIT))
    contrast = list(pair_rows(CONTRAST))
    matched = list(pair_rows(MATCHED, natural=True))
    indirect = [(prompt.format(PLACEHOLDER), LABELS.index(kind)) for prompt, kind in INDIRECT]
    for (a, _), (b, _) in zip(matched[::2], matched[1::2], strict=True):
        assert Counter(TOKEN.findall(a.lower())) == Counter(TOKEN.findall(b.lower()))
    combined = fit+contrast+matched+indirect
    assert len({prompt for prompt, _ in combined}) == len(combined)
    return combined, len(fit), len(contrast), len(matched)


def fit_router(features, labels, train_size, pairs, penalty=.12):
    features = features.to(torch.float64)
    reference = features[:train_size+pairs]
    center = reference.mean(0)
    scale = (reference-center).square().sum(dim=1).mean().sqrt()
    design = (reference-center)/scale
    target = torch.nn.functional.one_hot(labels[:train_size+pairs], len(LABELS)).to(torch.float64)
    bias = target.mean(0)
    centered = target-bias
    if pairs:
        delta = (features[train_size:train_size+pairs]-center)/scale
        contrasts = delta[::2]-delta[1::2]
        paired_labels = labels[train_size:train_size+pairs][::2]
        desired = torch.nn.functional.one_hot(paired_labels, len(LABELS)).to(torch.float64)
        desired[:, 0] = -1
        design = torch.cat((design, contrasts))
        centered = torch.cat((centered, desired))
    gram = design @ design.T+penalty*torch.eye(len(design), dtype=design.dtype)
    weight = (design.T @ torch.linalg.solve(gram, centered))/scale
    return weight, bias-center @ weight


def lexical_features(prompts, count):
    vocab = sorted({tok for prompt in prompts[:count] for tok in TOKEN.findall(prompt.lower())})
    vectors = [Counter(TOKEN.findall(prompt.lower())) for prompt in prompts]
    return torch.tensor([[row[key] for key in vocab] for row in vectors], dtype=torch.float64)


def score(predicted, expected, offset, length):
    actual = predicted[offset:offset+length]
    expected = expected[offset:offset+length]
    return {"correct": int((actual == expected).sum()), "cases": length,
            "false_edits": int(((actual != 0) & (expected == 0)).sum()),
            "missed_edits": int(((actual == 0) & (expected != 0)).sum()),
            "wrong_attribute": int(((actual != 0) & (expected != 0) & (actual != expected)).sum())}


def align_intervention(model, tokenizer, prompts, features, weight, bias, offset, length):
    # Replace only coordinates that the learned routing logits can observe.
    # The sham uses an equal-norm edit orthogonal to those coordinates.
    tests = features[offset:offset+length].to(torch.float64)
    donor = torch.arange(length) ^ 1
    directions, norms, _ = torch.linalg.svd(weight, full_matrices=False)
    space = directions[:, norms > norms[0]*1e-10]
    delta = tests[donor]-tests
    patch = delta @ space @ space.T
    noise = torch.arange(1, tests.shape[1]+1, dtype=torch.float64)
    noise -= (noise @ space) @ space.T
    sham = patch.norm(dim=1, keepdim=True)*noise/noise.norm()
    live = []
    for perturbation in (patch, sham):
        activation = previous.encode(model, tokenizer, prompts[offset:offset+length], perturbation)
        live.append(activation.to(torch.float64) @ weight + bias)
    original = tests @ weight+bias
    observed, control = live
    # Rebatching the requested subset can change floating-point kernels.
    assert (observed-original[donor]).abs().max() < 1e-4
    assert (control-original).abs().max() < 1e-4
    reference = original.argmax(1)
    return {"pairs": length//2, "subspace_rank": space.shape[1],
            "donor_decision_matches": int((observed.argmax(1) == reference[donor]).sum()),
            "patch_route_changes": int((observed.argmax(1) != reference).sum()),
            "sham_route_changes": int((control.argmax(1) != reference).sum()),
            "max_live_logit_error": float((observed-original[donor]).abs().max())}


def evaluate(snapshot):
    checkpoint_hash = base.digest(snapshot/"model.safetensors")
    tokenizer = base.AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    tokenizer.padding_side = "right"
    model = base.AutoModelForCausalLM.from_pretrained(snapshot, local_files_only=True, dtype=torch.float32,
                                                     attn_implementation="sdpa").eval()
    fixtures, train, pairs, matched = inputs()
    prompts = [p for p, _ in fixtures]
    truth = torch.tensor([y for _, y in fixtures])
    features = previous.encode(model, tokenizer, prompts)
    dense, dense_bias = fit_router(features, truth, train+pairs, 0)
    # Same labeled training rows in both arms. The matched arm adds the
    # antisymmetric differences of the last two fit pairs.
    paired, paired_bias = fit_router(features, truth, train, pairs)
    combined_lexical = lexical_features(prompts, train+pairs)
    lex, lex_bias = fit_router(combined_lexical, truth, train+pairs, 0)
    scales = torch.nn.functional.normalize(features.to(torch.float64))
    nearest = (scales @ scales[:train+pairs].T).argmax(dim=1)
    predictions = {
        "bag_of_words": (combined_lexical @ lex + lex_bias).argmax(1),
        "nearest_activation": truth[nearest],
        "label_only_ridge": (features.to(torch.float64) @ dense + dense_bias).argmax(1),
        "matched_differences": (features.to(torch.float64) @ paired + paired_bias).argmax(1),
    }
    offset = train+pairs
    bow = predictions["bag_of_words"][offset:offset+matched]
    assert torch.equal(bow[::2], bow[1::2])
    results = {arm: {"matched": score(values, truth, offset, matched),
                     "indirect": score(values, truth, offset+matched, len(prompts)-offset-matched)}
               for arm, values in predictions.items()}
    # Actually apply the selected edit to the original model on named prompts.
    # The classifier has no access to the decision logits or the answer labels.
    lookup = {(name, kind): value for name, kind, value in previous.SEQUENCE}
    named = [text.replace(PLACEHOLDER, name) for text in prompts[offset:] for name in previous.NAMES]
    labels = [value for idx in range(offset, len(prompts)) for value in [LABELS[truth[idx]]]*len(previous.NAMES)]
    routed = [LABELS[pred] for pred in predictions["matched_differences"][offset:] for _ in previous.NAMES]
    head = model.get_output_embeddings().weight.detach()
    edit_vectors, targets = {}, {}
    rival = [tokenizer.encode(word, add_special_tokens=False)[0] for word in base.DISTRACTORS]
    for key, word in lookup.items():
        ids = tokenizer.encode(word, add_special_tokens=False)
        assert len(ids) == 1
        targets[key] = ids[0]
        vector = head[ids[0]]-head[rival].mean(0)
        edit_vectors[key] = vector*(14/(head[ids[0]] @ vector))
    entities = list(previous.NAMES)*((len(prompts)-offset))
    hidden = previous.encode(model, tokenizer, named)
    zero = torch.zeros_like(hidden[0])
    deltas = torch.stack([edit_vectors.get((entity, label), zero) for entity, label in zip(entities, routed, strict=True)])
    moved = previous.encode(model, tokenizer, named, deltas)
    restored = previous.encode(model, tokenizer, named)
    assert torch.equal(hidden, restored)
    assert torch.equal(moved, hidden+deltas)
    base_tokens = previous.logits(hidden, head).argmax(1).tolist()
    altered = previous.logits(moved, head).argmax(1).tolist()
    pos = [(i, targets[name, label]) for i, (name, label) in enumerate(zip(entities, labels, strict=True))
           if label != "other"]
    negatives = [i for i, label in enumerate(labels) if label == "other"]
    return {
        "format": "visuaml-local-attribute-router-v1", "checkpoint": snapshot.name,
        "weights_sha256": checkpoint_hash,
        "prompts": fixtures, "fit": train, "matched_training": pairs, "matched_test": matched,
        "metrics": results, "predictions": {name: value.tolist() for name, value in predictions.items()},
        "interchange": align_intervention(model, tokenizer, prompts, features, paired, paired_bias, offset, matched),
        "live_edits": {"correct": sum(altered[i] == goal for i, goal in pos), "positives": len(pos),
                       "negative_activation": sum(routed[i] != "other" for i in negatives),
                       "negative_top1_changes": sum(base_tokens[i] != altered[i] for i in negatives),
                       "negatives": len(negatives), "restored_bit_exact": True},
    }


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
        print("Reproduced attribute routing, matched interventions and live edits.")
    print(json.dumps({key: receipt[key] for key in ("metrics", "interchange", "live_edits")}, indent=2))


if __name__ == "__main__":
    main()
