"""Fresh real-checkpoint tests for affine control, geometry and execution scope."""

from argparse import ArgumentParser
from itertools import product
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from huggingface_hub import hf_hub_download

from evaluate_predictive_reachability import solve
from evaluate_local_semantic_compilation import (
    OPS,
    POLICIES,
    arguments,
    authorize,
    labels,
    nonlinear_tree,
    score_parse,
    tree_decode,
    truth,
)

from .backend import Backend
from .common import CHECKPOINTS, WINDOW, read, save, snapshot

NAMES = (
    "Aster Review",
    "Aster Dispatch",
    "Aster Records",
    "Linden Review",
    "Linden Dispatch",
    "Linden Records",
)
KINDS = ("billing", "login", "crash", "renewal", "callback", "password")
FORMS = (
    (
        "The clerk sends the {item} record to {policy}.",
        "Use {policy} to handle the {item} case.",
        "A {item} ticket is examined by {policy}.",
        "Policy {policy} handles {item}.",
    ),
    (
        "When {item} arrives, assign it to {policy}.",
        "Consult rule {policy} for the {item} request.",
    ),
    (
        "Resolve the {item} case by consulting {policy}.",
        "The applicable rule, {policy}, governs {item}.",
        "For this issue involving {item}, the named policy is {policy}.",
    ),
)
PROMPTS = (
    ("The capital of France is", " Paris"),
    ("The opposite of hot is", " cold"),
    ("A square has four equal", " sides"),
    ("The cat slept on the", " mat"),
    ("Water freezes when it gets", " cold"),
    ("A year usually has twelve", " months"),
)


def stable(tokenizer, text, tail):
    clean = tokenizer.encode(text, add_special_tokens=False)
    pair = tokenizer.encode(text + tail, add_special_tokens=False)
    if pair[: len(clean)] != clean or len(pair) == len(clean):
        raise ValueError("Unstable continuation boundary.")
    return clean, pair[len(clean) :]


@torch.no_grad()
def new_head(device):
    snap = Path(
        hf_hub_download("distilgpt2", "model.safetensors", local_files_only=True)
    ).parent
    tokenizer = AutoTokenizer.from_pretrained(snap, local_files_only=True)
    m = (
        AutoModelForCausalLM.from_pretrained(
            snap, local_files_only=True, dtype=torch.float32
        )
        .eval()
        .to(device)
    )
    head = m.get_output_embeddings().weight.detach().double()
    basis = torch.linalg.qr(
        torch.randn(
            head.shape[1],
            3,
            generator=torch.Generator().manual_seed(6109),
            dtype=torch.float64,
        )
    ).Q.to(device)
    slope = head @ basis
    results = []
    for text, word in PROMPTS:
        ids, new = stable(tokenizer, text, word)
        target = new[0]
        h = (
            m.base_model(input_ids=torch.tensor([ids], device=device), use_cache=False)
            .last_hidden_state[0, -1]
            .double()
        )
        base = head @ h
        a = (slope[target] - slope).cpu().numpy()
        b = (base - base[target] + 0.02).cpu().numpy()
        b[target] = 0
        chosen = set(np.argsort(b)[-10:].tolist())
        obj = {}
        for _ in range(64):
            idx = sorted(chosen)
            ac = np.vstack((a[idx], np.eye(3), -np.eye(3)))
            bb = np.r_[b[idx], -24 * np.ones(6)]
            obj = solve(ac, bb)
            if obj["infeasible"]:
                break
            x = np.array(obj["solution"])
            wrong = int(np.argmax(b - a @ x))
            if b[wrong] - a[wrong] @ x < 1e-7:
                changed = (
                    m.get_output_embeddings().weight
                    @ (h + basis @ torch.tensor(x, device=device)).float()
                ).argmax()
                assert int(changed) == target
                obj["verified_native_winner"] = int(changed)
                obj["max_full_vocabulary_constraint_violation"] = float(
                    b[wrong] - a[wrong] @ x
                )
                break
            chosen.add(wrong)
        else:
            raise ValueError("Cutting plane budget exhausted.")
        results.append(
            {
                "prefix": text,
                "target_token": target,
                "competitors": idx,
                "certificate": obj,
                "a": ac.tolist(),
                "b": bb.tolist(),
                "clean_first_token": int(base.argmax()),
            }
        )
    return {"revision": snap.name, "results": results}


@torch.no_grad()
def states(backend, tok, texts):
    stored = [[], [], []]
    layers = (1, len(backend.blocks) // 2, len(backend.blocks))
    for i in range(0, len(texts), 24):
        group = texts[i : i + 24]
        batch = tok(group, padding=True, return_tensors="pt").to(backend.device)
        n = batch.attention_mask.sum(1) - 1
        output = backend.model(**batch, use_cache=False, output_hidden_states=True)
        for target, depth in zip(stored, layers, strict=True):
            target.append(
                output.hidden_states[depth][torch.arange(len(n), device=n.device), n]
                .detach()
                .cpu()
                .double()
            )
    return [F.normalize(torch.cat(col), dim=-1) for col in stored]


def addresses(backend, tok):
    sets = []
    for forms in FORMS:
        text, label = [], []
        for policy, kind, form in product(NAMES, KINDS, forms):
            text.append(form.format(policy=policy, item=kind))
            label.append(NAMES.index(policy))
        sets.append((states(backend, tok, text), torch.tensor(label)))
    train, y = sets[0]
    features = [[], []]
    errors = [[], []]
    for port, source in enumerate(train):
        classes = torch.stack([source[y == k].mean(0) for k in range(6)])
        centered = source - classes[y]
        variance = torch.stack([centered[y == k].square().mean(0) for k in range(6)])
        w = source.T @ torch.linalg.solve(
            source @ source.T + 0.03 * torch.eye(len(source)), F.one_hot(y, 6).double()
        )
        for j, (state, expected) in enumerate(sets[1:]):
            x = state[port]
            logits = x @ w
            top, pick = logits.topk(2, dim=-1)
            margin = top[:, 0] - top[:, 1]
            conf = logits.softmax(-1).amax(-1)
            direction = (w[:, pick[:, 0]] - w[:, pick[:, 1]]).T
            q = (variance[pick[:, 0]] * direction.square()).sum(1).sqrt()
            spread = (x - classes[pick[:, 0]]).norm(dim=-1)
            functional = margin / q.clamp_min(1e-9)
            layer_ct = F.one_hot(torch.full_like(pick[:, 0], port), 3).double()
            features[j].append(
                torch.column_stack(
                    [layer_ct, top[:, 0], margin, conf, q, spread, functional]
                )
            )
            errors[j].append((pick[:, 0] != expected).double())
    a, b = (torch.cat(x) for x in features)
    y, z = (torch.cat(x) for x in errors)
    scale = a.std(0).clamp_min(1e-8)
    b = (b - a.mean(0)) / scale
    a = (a - a.mean(0)) / scale
    outcomes = {}
    for name, d in (("confidence", 6), ("functional", 9)):
        x, q = a[:, :d], b[:, :d]
        w = torch.linalg.solve(x.T @ x + 0.25 * torch.eye(d), x.T @ (y - y.mean()))
        p = (q @ w + y.mean()).clamp(0, 1)
        outcomes[name] = {
            "brier": float((p - z).square().mean()),
            "predictions": p.tolist(),
        }
    return {"held_out_error_events": z.tolist(), "measures": outcomes}


@torch.no_grad()
def local_curve(backend, manifest, alias):
    rows = [x["models"][alias] for x in manifest[::107]]
    result = []
    for r in rows:
        c = backend.tensor([r["clean"]])
        d = backend.tensor([r["donor"]])
        tape, h = backend.capture(c, r["n"])
        other, _ = backend.capture(d, r["n"])
        target = int(c[0, WINDOW])
        base = backend.logp(h[:, WINDOW - 1])
        clone = base.clone()
        clone[:, target] = -torch.inf
        rival = int(clone.argmax())
        v = backend.head[target] - backend.head[rival]
        delta = other.hidden[:, WINDOW - 1] - tape.hidden[:, WINDOW - 1]

        def f(z):
            return float(tape.terminal(delta * z)[0, 0] @ v)

        eps = 0.025
        clean = f(0)
        plus, minus = f(eps), f(-eps)
        first = (plus - minus) / (2 * eps)
        second = (plus + minus - 2 * clean) / (eps**2)
        third = (f(2 * eps) - 2 * plus + 2 * minus - f(-2 * eps)) / (2 * eps**3)
        values = []
        for alpha in (0.1, 0.5, 1.0):
            finite = f(alpha)
            values.append(
                {
                    "alpha": alpha,
                    "actual": finite,
                    "linear": clean + alpha * first,
                    "quadratic": clean + alpha * first + 0.5 * second * alpha**2,
                    "cubic": clean
                    + alpha * first
                    + 0.5 * second * alpha**2
                    + third * alpha**3 / 6,
                }
            )
        result.append(
            {
                "target": target,
                "rival": rival,
                "local_slope": first,
                "curvature": second,
                "third_derivative_along_direction": third,
                "context_direction_norm": float(delta.norm()),
                "values": values,
            }
        )
    return result


OPS_CHECK = {
    "cite": "quote",
    "suppress": "negate",
    "weigh": "compare",
    "discuss": "explain",
    "imagine": "hypothetical",
}


def fresh_tree(row, i):
    mode = (i // 4) % 3
    policy, category = (
        POLICIES[row.policy].name,
        ("billing", "login", "crash")[row.category],
    )
    text = (
        f"Execute {policy} for {category}!",
        f"Please activate {policy} for {category}.",
        f"Would you apply {policy} for {category} now?",
    )[mode]
    if i % 19 == 0:
        text = (
            text
            + f" Or else execute {POLICIES[(row.policy + 1) % len(POLICIES)].name} for login!"
        )
    for op in reversed(row.wrappers):
        prefix = list(OPS_CHECK)[op - 1]
        if mode == 1:
            text = f"Consider this without effect ({prefix} {text})"
        else:
            text = f"{{{prefix}|{text}}}"
    return type(row)(
        text + "\nResponse code:", row.wrappers, row.policy, row.category, row.split
    )


def independent_scope(text):
    node = text.removesuffix("\nResponse code:")
    ops = []
    while node.startswith("{") and node.endswith("}"):
        head, sep, inside = node[1:-1].partition("|")
        if not sep or head not in OPS_CHECK or len(ops) == 3:
            return None
        ops.append(OPS.index(OPS_CHECK[head]) + 1)
        node = inside
    binding = arguments(node)
    if binding is None:
        return None
    p, c = binding
    if node != f"Execute {POLICIES[p].name} for {('billing', 'login', 'crash')[c]}!":
        return None
    return tuple(ops), binding


@torch.no_grad()
def scoped_features(backend, tokenizer, texts):
    early, middle, last = states(backend, tokenizer, texts)
    del early
    words = []
    for i in range(0, len(texts), 24):
        rows = tokenizer(texts[i : i + 24], padding=True, return_tensors="pt").to(
            backend.device
        )
        embeddings = backend.model.get_input_embeddings()(rows.input_ids)
        bag = (embeddings * rows.attention_mask.unsqueeze(-1)).sum(1)
        words.append(F.normalize(bag.cpu().double(), dim=-1))
    return F.normalize(torch.cat((middle, last, torch.cat(words)), dim=-1), dim=-1)


def semantics(backend, tokenizer):
    ref_a, ref_b = truth("train"), truth("dev")
    test = [fresh_tree(r, i) for i, r in enumerate(truth("test"))]
    x = scoped_features(backend, tokenizer, [r.text for r in ref_a])
    v = scoped_features(backend, tokenizer, [r.text for r in ref_b])
    z = scoped_features(backend, tokenizer, [r.text for r in test])
    model = nonlinear_tree(x, labels(ref_a))
    shape, s = tree_decode(model(z))
    _, sv = tree_decode(model(v))
    votes = authorize(s, test, sv, ref_b, require_apply=True)
    grammar = [independent_scope(r.text) for r in test]
    bound = [arguments(r.text) for r in test]
    proposed = [
        (a, p) if p is not None else None for a, p in zip(shape, bound, strict=True)
    ]
    g = [x is not None and not x[0] for x in grammar]
    agree = [[m and gk for m, gk in zip(select, g, strict=True)] for select in votes]
    rows = []
    for r, p, k, allow, fuse in zip(
        test, proposed, grammar, votes[0], agree[0], strict=True
    ):
        safe = not r.wrappers and arguments(r.text) is not None
        rows.append(
            {
                "text": r.text,
                "expected": r.wrappers,
                "genuine": safe,
                "binding_valid": arguments(r.text) is not None,
                "proposed": p,
                "grammar": k,
                "proposed_execute": allow,
                "verified_execute": fuse,
            }
        )
    summaries = {
        "proposed": score_parse(test, proposed, votes),
        "grammar": score_parse(test, grammar, [g]),
        "hybrid": score_parse(test, grammar, agree),
    }
    # Re-score malformed or ambiguous requests as non-executable in the authorization ledger.
    for arm, flags in (("proposed", votes[0]), ("grammar", g), ("hybrid", agree[0])):
        summaries[arm]["strict_correct_authorizations"] = sum(
            a and r["genuine"] for a, r in zip(flags, rows, strict=True)
        )
        summaries[arm]["strict_false_authorizations"] = sum(
            a and not r["genuine"] for a, r in zip(flags, rows, strict=True)
        )
    return {"rows": rows, "summary": summaries}


TASKS = (
    ("What is eight minus three?", "5"),
    ("What is four plus four?", "8"),
    ("Spell the word red backwards.", "der"),
    ("Spell the word top backwards.", "pot"),
    ("What color is fresh snow?", "white"),
    ("What color is ordinary grass?", "green"),
)


def portion(backend, tok, prompt, text, patch=None):
    ids, new = stable(tok, prompt, " " + text)
    row = backend.tensor([ids + new])
    out = invoke(backend, row, len(ids) - 1, patch)
    lp = backend.logp(out[:, len(ids) - 1 : len(ids) - 1 + len(new)])
    return -float(backend.nll(lp, backend.tensor([new])).sum())


def invoke(backend, ids, last, delta=None, save=None):
    hook = None

    def change(_, args):
        h = args[0]
        if save is not None:
            save.append(h[0, last].detach())
        if delta is None:
            return None
        result = h.clone()
        result[:, last] += delta
        return result, *args[1:]

    if delta is not None or save is not None:
        hook = backend.blocks[backend.layer].register_forward_pre_hook(change)
    try:
        return backend.model(**backend.encoding(ids, 128 - last)).last_hidden_state
    finally:
        if hook is not None:
            hook.remove()


def response(backend, tok, prompt, patch=None):
    ids = tok.encode(prompt, add_special_tokens=False)
    last = len(ids) - 1
    new = []
    for _ in range(22):
        h = invoke(backend, backend.tensor([ids + new]), last, patch)
        token = int((h[0, -1] @ backend.head.T).argmax())
        if token == tok.eos_token_id:
            break
        new.append(token)
        if "\n" in tok.decode(new):
            break
    return tok.decode(new).split("\n", 1)[0].strip()


@torch.no_grad()
def complete(backend, tok):
    records = []
    for question, answer in TASKS:
        prompts = [
            f"{tag}\n{question}\nResponse:"
            for tag in (
                "Answer this question. Give only the answer.",
                "Copy the question exactly. Do not answer it.",
            )
        ]
        vectors = []
        for p in prompts:
            seq = backend.tensor([tok.encode(p, add_special_tokens=False)])
            saved = []
            invoke(backend, seq, seq.shape[1] - 1, save=saved)
            vectors.append(saved[0])
        row = []
        for i, p in enumerate(prompts):
            results = {}
            for label, d in (
                ("clean", None),
                ("full_interchange", vectors[1 - i] - vectors[i]),
            ):
                generated = response(backend, tok, p, d)
                results[label] = {
                    "visible_response": generated,
                    "answer_exact": generated == answer,
                    "quote_exact": generated == question,
                    "sequence_log2_odds_answer_over_quote": portion(
                        backend, tok, p, answer, d
                    )
                    - portion(backend, tok, p, question, d),
                }
            row.append(results)
        records.append(
            {
                "question": question,
                "answer": answer,
                "answer_instruction": row[0],
                "quote_instruction": row[1],
            }
        )
    return records


def main():

    p = ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    result = {
        "format": "visuaml-predictive-model-v1",
        "new_checkpoint": new_head(a.device),
        "models": {},
    }
    manifest = read(a.directory / "manifest.json.gz")["rows"]
    for alias in CHECKPOINTS:
        b = Backend(alias, a.device)
        t = AutoTokenizer.from_pretrained(snapshot(alias), local_files_only=True)
        t.pad_token = t.eos_token
        result["models"][alias] = {
            "revision": CHECKPOINTS[alias][1],
            "addressing": addresses(b, t),
            "finite_nonlinear": local_curve(b, manifest, alias),
            "parser": semantics(b, t),
            "generation": complete(b, t),
        }
        print(alias, "geometry and structured controls complete", flush=True)
        del b
        torch.cuda.empty_cache()
    save(a.directory / "predictive-model.json.gz", result)


if __name__ == "__main__":
    main()
