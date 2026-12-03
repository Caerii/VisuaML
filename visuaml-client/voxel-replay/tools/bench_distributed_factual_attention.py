"""Fit distributed factual cache edits using a compressed attention surrogate."""

from argparse import ArgumentParser
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import torch
from transformers.models.qwen3_5 import modeling_qwen3_5 as native

from bench_guarded_attention_generation import NOTEBOOK_CASES
from bench_qwen_answer_free_edits import FIT, contains_answer
from bench_qwen_matched_cache_placement import greedy_batch
from qwen_attention_code_edit import Site, prepare
from qwen_attention_write_transfer import CONTEXTS, FIXTURES, context, unchanged
from qwen_continuation_aware_edit import with_delay
from qwen_donor_free_attention import readouts
from qwen_donor_free_memory import clone_graph, margin
from qwen_reversible_attention import DISTRACTOR
from trace_qwen_memory_edit import Experiment
from visuaml.fast_weights.operator_catalogue import CatalogueEntry, CatalogueIndex
from visuaml.fast_weights.sparse_attention import sparse_attention_components


DOSE = 20.
STEPS = 56
HELD = ("\nThe carrier had left a note under the door.",
        "\nBy midmorning, the lights in the ground-floor hallway were off.")
ARMS = ("clean", "rebuild", "single", "pair", "distributed_additive", "distributed")


@contextmanager
def capture(layers, positions):
    original = native.eager_attention_forward
    tape = []

    def sparse(attn, q, k, v, mask, *args, **kwargs):
        out, probabilities = original(attn, q, k, v, mask, *args, **kwargs)
        if attn not in layers:
            return out, probabilities
        layer, head = layers[attn]
        width = attn.num_key_value_groups
        group = slice(head * width, (head+1) * width)
        leaf = torch.zeros_like(out, requires_grad=True)
        # Compute an independent normalized baseline from the captured native operands.
        queries = q[0, group, 0].detach().float() * kwargs["scaling"]
        values = v[0, head].detach().float()
        scores = queries @ k[0, head].detach().float().T
        weights = scores.softmax(-1)
        p = weights[:, positions]
        remaining = weights.clone()
        remaining[:, positions] = 0
        record = (layer, queries.cpu(), p.cpu(), values[list(positions)].cpu(),
                  remaining.sum(-1).cpu(), (remaining @ values).cpu())
        tape.append((leaf, group, record))
        return out + leaf, probabilities

    native.eager_attention_forward = sparse
    try:
        yield tape
    finally:
        native.eager_attention_forward = original


def branch(exp, base, cue, labels, layers, positions):
    cache = exp.repeat_cache(base, 1)
    scores, endpoints = [], []
    with torch.enable_grad(), capture(layers, positions) as tape:
        for i, token in enumerate(cue + labels[:-1]):
            out = exp.step([[token]], cache)
            cache = clone_graph(out.past_key_values)
            if i >= len(cue)-1:
                scores.append(margin(out.logits, labels[i-len(cue)+1])[0])
                endpoints.append(len(tape))
        causal = torch.zeros((len(scores), len(tape), *tape[0][2][1].shape))
        for i, (score, end) in enumerate(zip(scores, endpoints, strict=True)):
            grads = torch.autograd.grad(score, [entry[0] for entry in tape[:end]],
                                        retain_graph=i+1 < len(scores), allow_unused=True)
            for j, (g, (_, group, _)) in enumerate(zip(grads, tape[:end], strict=True)):
                if g is not None:
                    causal[i, j] = g[0, 0, group].float().cpu()
    return [x[2] for x in tape], causal, torch.tensor([float(s.detach()) for s in scores])


def pack(branches, desired):
    records = [r for tape, _, _ in branches for r in tape]
    layer, q, p, v, mass, rest = zip(*records, strict=True)
    scores = torch.cat([s for _, _, s in branches])
    adjoints = torch.zeros((len(scores), len(records), *q[0].shape))
    row = col = 0
    for tape, grad, margins in branches:
        adjoints[row:row+len(margins), col:col+len(tape)] = grad
        row += len(margins)
        col += len(tape)
    return (torch.tensor(layer), torch.stack(q), torch.stack(p),
            torch.stack(v).unsqueeze(1), (torch.stack(mass), torch.stack(rest)),
            adjoints, scores, torch.tensor(desired))


def predict(tape, point, interaction):
    layers, query, p, v, rest, adj, clean, _ = tape
    pairs = point[layers]
    delta = torch.einsum("rhd,rsd->rhs", query, pairs[:, :, 0])
    key, payload, mixed = sparse_attention_components(p, v, rest, delta, pairs[:, None, :, 1])
    overall = key + payload + mixed if interaction else key + payload
    return clean + adj.flatten(start_dim=1) @ overall.flatten()


def subspace(tape, policy):
    # Select a mask on layer and token position. Keys and values share that mask.
    layers = int(tape[0].max()) + 1
    if policy == "single":
        return list(torch.eye(layers*2).reshape(-1, layers, 2, 1, 1))
    if policy == "pair":
        return [v.expand(-1, 2, -1, -1) for v in torch.eye(layers).reshape(layers, layers, 1, 1, 1)]
    return [torch.ones(layers, 2, 1, 1)]


def fit(tape, policy):
    width = tape[1].shape[-1]
    clean, desired = tape[-2:]
    floor = torch.where(desired, .5, torch.minimum(clean, torch.full_like(clean, .125)))
    floor = floor - (~desired & (clean <= 0)) * .125
    suggested = []
    for mask in subspace(tape, policy):
        tick = perf_counter()
        layers, query, p, v, rest, adj, _, _ = tape
        allowed = mask[:, :, 0, 0].any(dim=1)[layers]
        active = (layers[allowed], query[allowed], p[allowed], v[allowed],
                  (rest[0][allowed], rest[1][allowed]), adj[:, allowed], clean, desired)
        point = torch.zeros((*mask.shape[:2], 2, width), requires_grad=True)
        estimator = policy != "distributed_additive"
        opt = torch.optim.Adam((point,), lr=.16)
        for _ in range(STEPS):
            opt.zero_grad(set_to_none=True)
            scores = predict(active, point * mask, estimator)
            gap = (floor - scores).clamp_min(0).square()
            loss = torch.where(desired, gap, 4*gap).sum() + .002 * point.square().sum()
            loss.backward()
            opt.step()
            with torch.no_grad():
                point.mul_(mask)
                point.mul_((DOSE / point.norm().clamp_min(DOSE)))
        with torch.no_grad():
            forecast = predict(active, point, estimator)
            rank = float(torch.where(desired, (floor-forecast).clamp_min(0).square(),
                                     4*(floor-forecast).clamp_min(0).square()).sum())
        suggested.append((rank, point.detach(), forecast.tolist(), perf_counter()-tick))
    winner = min(suggested, key=lambda x: x[0])
    return winner[1], {"predicted_margins": winner[2], "loss": winner[0],
                       "proposals": len(suggested), "fit_seconds": sum(x[3] for x in suggested)}


@torch.no_grad()
def apply(exp, base, footprint, positions, point):
    out = exp.repeat_cache(base, 1)
    realized = []
    for j, (layer, head) in enumerate(footprint):
        for z, pos in enumerate(positions):
            for f, name in enumerate(("keys", "values")):
                tensor = getattr(out.layers[layer], name)[0, head, pos]
                previous = tensor.float()
                tensor.copy_((previous + point[j,z,f].to(exp.device)).to(tensor.dtype))
                realized.append((tensor.float()-previous).square().sum().item())
    return out, float(sum(realized)**.5)


def count(episodes):
    totals = {}
    for row in episodes:
        for arm, measured in row.get("arms", {}).items():
            for condition, probe in measured["greedy"].items():
                stats = totals.setdefault(arm, {}).setdefault(condition, dict(n=0,target=0,guards=0,joint=0))
                reads = probe["reads"]
                target = reads["notebook"]["exact"]
                guards = reads["archive"]["exact"] and reads["country"]["exact"]
                stats["n"] += 1
                stats["target"] += target
                stats["guards"] += guards
                stats["joint"] += target and guards
    return totals


def run(args):
    torch.set_num_threads(2)
    raw = args.footprint.read_bytes()
    source = json.loads(raw)
    tokenizer = sha256((args.checkpoint / "tokenizer.json").read_bytes()).hexdigest()
    if (source["checkpoint"], source["tokenizer_sha256"]) != (args.checkpoint.name, tokenizer):
        raise ValueError("The frozen footprint belongs to a different checkpoint or tokenizer.")
    selected = [Site(x["layer"], x["head"], x["region"], tuple(x["fields"]))
                for x in source["selected_before_pruning"]]
    if any(s.region != "code" or s.fields != ("keys", "values") for s in selected):
        raise ValueError("Expected frozen code-token key/value records.")
    footprint = [(s.layer, s.head) for s in selected]
    if len({layer for layer, _ in footprint}) != len(footprint):
        raise ValueError("The surrogate uses one cache head per selected layer.")
    exp = Experiment(args.checkpoint, args.device)
    exp.model.set_attn_implementation("eager")
    exp.model.requires_grad_(False)
    layers = {exp.layers[layer].self_attn: (row, head) for row, (layer, head) in enumerate(footprint)}
    study = [(subject, prepare(exp, subject, before, after, DISTRACTOR), exp.ids(" "+before))
             for subject, before, after in NOTEBOOK_CASES]
    for fixture in (FIXTURES[1], FIXTURES[2], FIXTURES[5]):
        result = context(exp, fixture, *CONTEXTS[0][1:])
        case, before = result if result is not None else (None, None)
        study.append((fixture[0], case, before))
    rows = []
    receipt = {"checkpoint": args.checkpoint.name, "tokenizer_sha256": tokenizer,
               "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
               "footprint_sha256": sha256(raw).hexdigest(), "positions_per_layer": 2,
               "layer_heads": footprint, "dose": DOSE, "steps_per_mask": STEPS,
               "fit": FIT, "held_out": HELD, "rows": rows}
    for subject, case, old in study:
        row = {"subject": subject}
        rows.append(row)
        if case is None:
            row["excluded"] = "tokenization"
            continue
        with torch.no_grad():
            base, corrected = (exp.prefill(x) for x in case[1])
            baseline = readouts(exp, base, case)
        if not unchanged(baseline, old):
            row.update(excluded="initial exact recall", clean=baseline)
            print(subject, row["excluded"], flush=True)
            continue
        positions = (case[-1]["first"].start, case[-1]["second"].start)
        branches, desired = [], []
        fit_conditions = [case, with_delay(case, exp.ids(FIT))]
        for fitted in fit_conditions:
            for label, (cue, values) in enumerate(zip(fitted[4], (case[2][1], case[2][0], case[3]), strict=True)):
                branches.append(branch(exp, base, cue, values, layers, positions))
                desired.extend([label == 0]*len(values))
        data = pack(branches, desired)
        caches = [base, corrected]
        row["clean_fit_margins"] = data[-2].tolist()
        row["arms"] = {a: {"greedy": {}} for a in ARMS}
        for policy in ARMS[2:]:
            point, evidence = fit(data, policy)
            staged, realized = apply(exp, base, footprint, positions, point)
            if realized > DOSE * 1.002:
                raise ValueError("A realized edit overshot the storage dose cap.")
            row["arms"][policy].update(evidence, realized_norm=realized)
            caches.append(staged)
        for label, text in (("direct", ""), ("fit", FIT), ("held1", HELD[0]), ("held2", HELD[1])):
            suffix = exp.ids(text)
            if contains_answer(exp, suffix, case[2][1]):
                raise ValueError("A probe includes the replacement answer.")
            for arm, result in zip(ARMS, greedy_batch(exp, caches, suffix, case), strict=True):
                row["arms"][arm]["greedy"][label] = result
        receipt["totals"] = count(rows)
        args.output.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf8")
        print(subject, {arm: sum(all(r["exact"] for r in p["reads"].values())
                                 for p in v["greedy"].values()) for arm,v in row["arms"].items()}, flush=True)
    receipt["totals"] = count(rows)
    index = CatalogueIndex().extend([
        CatalogueEntry.create(f"attention.distributed_sparse_surrogate.{name}", "motif",
                              "Multiple cache edits share an attention normalization",
                              tags=("qwen", "distributed_edit", "guarded_generation", name),
                              evidence={"checkpoint": args.checkpoint.name, "dose": DOSE,
                                        "scope": "factual notebook replacement and protected recall",
                                        "counts": receipt["totals"][name]})
        for name in ARMS[2:] if name in receipt["totals"]
    ])
    return {**receipt, "motif_catalogue": index.as_dict()}


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("checkpoint", "footprint", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8")
