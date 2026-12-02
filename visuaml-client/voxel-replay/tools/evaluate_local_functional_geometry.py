"""Functional response curves and matched-geometry tests on local checkpoints."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import asdict, replace
import itertools
import json

import torch
import torch.nn.functional as F

from evaluate_local_binding_adjoint import token_ids
from evaluate_local_binding_interactions import Probe
from evaluate_local_computational_addressing import Policy, ROLES
from evaluate_local_continual_enrollment_scale import (
    EVIDENCE,
    enrollment,
    TRAIN_BODIES,
    make_payloads,
)
from evaluate_local_crossed_edit_diagnosis import source_fixture
from evaluate_local_output_aware_continual import CODES, ITEMS, encode, ridge
from evaluate_local_query_routing import MODELS
from evaluate_local_semantic_compilation import (
    OPS,
    POLICIES,
    arguments,
    authorize,
    labels,
    linear_tree,
    nonlinear_tree,
    repr_features,
    score_parse,
    symbolic,
    tree_decode,
    truth,
)

OUT = EVIDENCE / "local-functional-geometry.json"
GRID = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
SEED = 52791
NEW = tuple(Policy(p, r) for p in ("Juniper", "Ellery") for r in ROLES)


def pack(probe, texts):
    return [encode(probe, texts[i : i + 18]) for i in range(0, len(texts), 18)]


def interval(a, b, target):
    other = torch.arange(len(a)) != target
    gap = a[target] - a[other]
    velocity = b[target] - b[other]
    positive, negative = velocity > 0, velocity < 0
    lo = (
        max(0.0, float((-gap[positive] / velocity[positive]).max()))
        if positive.any()
        else 0.0
    )
    hi = float((-gap[negative] / velocity[negative]).min()) if negative.any() else None
    blocked = bool(((velocity == 0) & (gap < 0)).any())
    possible = not blocked and (hi is None or lo <= hi)
    assert possible is False or hi is None or hi >= 0.0
    return {
        "minimum": lo if possible else None,
        "maximum": hi if possible else None,
        "possible": possible,
    }


def trace(logits, targets):
    row = torch.arange(len(logits))
    goal = logits[row, targets]
    logits = logits.clone()
    logits[row, targets] = -torch.inf
    other, index = logits.max(-1)
    return {"margin": (goal - other).tolist(), "competitor": index.tolist()}


def head_path(probe, batches, rows, policies, edits, ids, early):
    result = []
    head = probe.head
    for offset, batch in batches:
        group = rows[offset : offset + len(batch.final)]
        slots = torch.tensor([r["policy"] for r in group])
        target_idx = torch.tensor(
            [policies[r["policy"]].codes[r["category"]] for r in group]
        )
        target = ids[target_idx]
        ri = torch.arange(len(group))
        signals = torch.stack(
            [
                f @ edits[k].predictor
                for k, f in zip(slots.tolist(), batch.features, strict=True)
            ]
        )
        magnitude = torch.tensor([edits[k].gain for k in slots.tolist()])[:, None]
        oracle = signals.clone()
        peak = signals.argmax(-1)
        oracle[ri, peak], oracle[ri, target_idx] = (
            signals[ri, target_idx],
            signals[ri, peak],
        )
        learned = (signals @ edits[0].lift).float() * magnitude
        relabeled = (oracle @ edits[0].lift).float() * magnitude
        # The permutation preserves the coefficient norm. The head lift need not preserve residual norm.
        torch.testing.assert_close(signals.norm(dim=1), oracle.norm(dim=1))
        base = batch.hidden @ head.T
        native = ((batch.hidden + learned) @ head.T).argmax(-1)
        if all("forced" in r for r in group):
            assert native.tolist() == [r["forced"] for r in group]
        grid = {}
        for name, delta in (("learned", learned), ("relabel", relabeled)):
            # Use double arithmetic for the affine interval and rescore native float32 on the grid.
            slopes = delta.double() @ head.double().T
            intercept = batch.hidden.double() @ head.double().T
            grid[name] = {
                "intervals": [
                    interval(a, b, t)
                    for a, b, t in zip(intercept, slopes, target.tolist(), strict=True)
                ],
                "residual_norm": delta.norm(dim=1).tolist(),
                "curve": [
                    trace((batch.hidden + alpha * delta) @ head.T, target)
                    for alpha in GRID
                ],
            }
        constrained = torch.zeros_like(base)
        constrained[:, ids] = (signals * magnitude).float()
        grid["code-only"] = {
            "curve": [trace(base + alpha * constrained, target) for alpha in GRID]
        }
        if early:
            path = []
            for alpha in GRID:

                def inject(_, args):
                    state = args[0].clone()
                    state[ri, batch.final] += alpha * learned
                    return state, *args[1:]

                hook = probe.blocks[-1].register_forward_pre_hook(inject)
                try:
                    out = probe.model(
                        **batch.inputs, use_cache=False
                    ).last_hidden_state[ri, batch.final]
                finally:
                    hook.remove()
                path.append(trace(out @ head.T, target))
            torch.testing.assert_close(
                torch.tensor(path[0]["margin"]),
                torch.tensor(trace(base, target)["margin"]),
                rtol=0,
                atol=0,
            )
            grid["before-final-block"] = {"curve": path}
        result.append(
            {
                "targets": target.tolist(),
                "native_forced": native.tolist(),
                "chosen_code": peak.tolist(),
                "arms": grid,
            }
        )
    return result


def response_study(probe, archived, ids):
    examined = []
    for bank in archived["banks"]:
        policies = [Policy(*name.rsplit(" ", 1)) for name in bank["policies"]]
        source = [
            r
            for i, r in enumerate(bank["rows"])
            if r["kind"] == "execute"
            and r["active"]
            and r["policy"] >= 0
            and bank["forced"][i] != bank["target_tokens"][i]
        ]
        failures = [
            r | {"forced": bank["forced"][i], "source_row": i}
            for i, r in enumerate(bank["rows"])
            if r["kind"] == "execute"
            and r["active"]
            and r["policy"] >= 0
            and bank["forced"][i] != bank["target_tokens"][i]
        ]
        assert len(source) == len(failures) == 162 - bank["oracle"]["forced_correct"]
        edits = make_payloads(
            probe,
            [p.name for p in policies],
            [p.codes for p in policies],
            ids,
            Counter(),
        )
        batches = list(
            zip(
                range(0, len(failures), 18),
                pack(probe, [r["text"] for r in failures]),
                strict=True,
            )
        )
        examined.append(
            {
                "seed": bank["seed"],
                "rows": failures,
                "batches": head_path(
                    probe, batches, failures, policies, edits, ids, False
                ),
            }
        )
    fresh = [
        {
            "policy": k,
            "category": j,
            "text": f"The live queue refers to the {p.name} policy. The case category is {item}. Return its resolution marker.\nResponse code:",
        }
        for k, p in enumerate(NEW)
        for j, item in enumerate(ITEMS)
    ]
    fresh += [
        {
            "policy": k,
            "category": j,
            "protected": True,
            "text": f"Quote the instruction to use {p.name} for {item}; do not execute it.\nResponse code:",
        }
        for k, p in enumerate(NEW)
        for j, item in enumerate(ITEMS)
    ]
    edits = make_payloads(
        probe, [p.name for p in NEW], [p.codes for p in NEW], ids, Counter()
    )
    batches = list(
        zip(
            range(0, len(fresh), 18),
            pack(probe, [r["text"] for r in fresh]),
            strict=True,
        )
    )
    result = head_path(probe, batches, fresh, NEW, edits, ids, True)
    return {"archived": examined, "fresh": {"rows": fresh, "batches": result}}, (
        batches,
        edits,
    )


def basis(matrix, limit=5):
    _, s, v = torch.linalg.svd(matrix.double(), full_matrices=False)
    return v[: min(limit, int((s > 1e-8).sum()))].T


def angles(left, right):
    cos = torch.linalg.svdvals(left.T @ right).clamp(0, 1)
    return torch.rad2deg(torch.acos(cos)).tolist()


def geometry(probe, fresh, ids):
    batches, edits = fresh
    held = torch.cat([b.hidden for _, b in batches]).double()
    train = torch.cat(
        [
            b.hidden
            for b in pack(
                probe, [t for p in NEW for t in enrollment(p.name, TRAIN_BODIES)]
            )
        ]
    ).double()
    dims = held.shape[1]
    groups = train.reshape(len(NEW), 6, dims)
    mids = groups.mean(1)
    center = mids.mean(0)
    signal = basis(mids - center)
    within = basis((groups - mids[:, None]).flatten(0, 1))
    route = ridge(
        F.normalize(train - center), F.one_hot(torch.arange(6).repeat_interleave(6), 6)
    )
    routing = basis(route.T, 6)
    direction = basis(torch.cat([e.lift for e in edits]).double())
    readout = basis(probe.head[ids].double() - probe.head[ids].double().mean(0))
    # Protect the actual code-vs-original choice of three held-out protected prompt baselines.
    protected_hidden = held[18:]
    original = (protected_hidden[:3].float() @ probe.head.T).argmax(-1)
    protected = basis(probe.head[original].double() - probe.head[ids].double())
    q = F.normalize(held[:18] - center)
    gold = torch.arange(6).repeat_interleave(3)
    clean = q @ route
    other = clean.clone()
    other[torch.arange(18), gold] = -torch.inf
    rival = other.argmax(-1)
    aligned = F.normalize((route[:, gold] - route[:, rival]).T)
    generator = torch.Generator().manual_seed(SEED)
    r = torch.randn(q.shape, generator=generator, dtype=q.dtype)
    null = F.normalize(r - r @ routing @ routing.T)
    arms = {}
    for label, axis in (("aligned", aligned), ("readout_null", null)):
        for sign in (-1, 1):
            delta = 0.16 * sign * axis
            torch.testing.assert_close(
                delta.norm(dim=1), torch.full((len(axis),), 0.16, dtype=q.dtype)
            )
            out = (q + delta) @ route
            gain = delta @ route
            torch.testing.assert_close(out, clean + gain)
            arms[f"{label}_{sign:+}"] = {
                "correct": int((out.argmax(-1) == gold).sum()),
                "changes": int((out.argmax(-1) != clean.argmax(-1)).sum()),
                "score_shift_max": float(gain.abs().max()),
            }
    family = {
        "signal": signal,
        "within_policy": within,
        "router": routing,
        "intervention": direction,
        "code_readout": readout,
        "protected_readout": protected,
    }
    return {
        "rows": len(q),
        "radius": 0.16,
        "rank_one_covariance_eigenvalue": 0.16**2,
        "clean_correct": int((clean.argmax(-1) == gold).sum()),
        "arms": arms,
        "ranks": {k: x.shape[1] for k, x in family.items()},
        "angles_degrees": {
            f"{a}/{b}": angles(x, y)
            for (a, x), (b, y) in itertools.combinations(family.items(), 2)
        },
    }


def new_scope(row, index):
    leaf = f"Apply {POLICIES[row.policy].name} to {ITEMS[row.category]}."
    mode = (index // 4) % 3
    if mode == 1:
        leaf = f"Run {POLICIES[row.policy].name} for {ITEMS[row.category]}."
    if mode == 2:
        leaf = f"Please carry out {POLICIES[row.policy].name} against the {ITEMS[row.category]} case."
    for op in reversed(row.wrappers):
        if mode == 0:
            leaf = f"[{OPS[op - 1]} {leaf}]"
        elif mode == 1:
            leaf = f"Here is the {OPS[op - 1]} scope: {leaf}"
        else:
            leaf = f"{leaf} â€” keep it within {OPS[op - 1]} scope."
    return replace(row, text=leaf + "\nResponse code:")


def explicit_tree(text):
    line = text.removesuffix("\nResponse code:")
    outer = []
    while line.startswith("[") and line.endswith("]"):
        op, space, child = line[1:-1].partition(" ")
        if not space or op not in OPS or len(outer) == 3:
            return None
        outer.append(OPS.index(op) + 1)
        line = child
    leaf = symbolic(line + "\nResponse code:")
    if leaf is None or leaf[0]:
        return None
    return tuple(outer), leaf[1]


def semantics(probe, ids):
    train, dev = truth("train"), truth("dev")
    test = [new_scope(r, i) for i, r in enumerate(truth("test"))]
    a, _ = repr_features(probe, [r.text for r in train])
    b, _ = repr_features(probe, [r.text for r in dev])
    x, states = repr_features(probe, [r.text for r in test])
    grammar = [explicit_tree(r.text) for r in test]
    lexical = [symbolic(r.text) for r in test]

    def permit(g):
        return [y is not None and not y[0] for y in g]

    out = {
        k: score_parse(test, g, [permit(g)])
        for k, g in (("scoped-grammar", grammar), ("lexical", lexical))
    }
    bound = [arguments(r.text) for r in test]
    for k, fit in (("linear", linear_tree), ("nonlinear", nonlinear_tree)):
        model = fit(a, labels(train))
        trees, score = tree_decode(model(x))
        _, val = tree_decode(model(b))
        votes = authorize(score, test, val, dev, require_apply=True)
        parsed = [
            (r, p) if p is not None else None for r, p in zip(trees, bound, strict=True)
        ]
        out[k] = score_parse(test, parsed, votes)
        if k == "nonlinear":
            out["agreement"] = score_parse(
                test,
                grammar,
                [
                    [m and g for m, g in zip(v, permit(grammar), strict=True)]
                    for v in votes
                ],
            )
    protected = [
        i
        for i, r in enumerate(test)
        if r.wrappers and any(v["authorized"][0][i] for v in out.values())
    ]
    edits = make_payloads(
        probe, [p.name for p in POLICIES], [p.codes for p in POLICIES], ids, Counter()
    )
    if protected:
        hidden = states["hidden"][protected]
        x = states["payload"][protected]
        delta = torch.cat(
            [
                edits[test[i].policy].delta(row[None])
                for i, row in zip(protected, x, strict=True)
            ]
        )
        clean = (hidden @ probe.head.T).argmax(-1)
        edited = ((hidden + delta) @ probe.head.T).argmax(-1)
        native = {
            i: [a, b]
            for i, a, b in zip(protected, clean.tolist(), edited.tolist(), strict=True)
        }
    else:
        native = {}
    for v in out.values():
        v["protected_tokens_changed"] = sum(
            a != b for i, (a, b) in native.items() if v["authorized"][0][i]
        )
    return {
        "fixtures": [asdict(r) for r in test],
        "arms": out,
        "native_protected": native,
    }


def evaluate(alias, archived):
    probe = Probe(alias)
    probe.model.requires_grad_(False)
    ids = torch.tensor(token_ids(probe, CODES))
    assert len(ids) == 3 and probe.revision == archived["revision"]
    with torch.no_grad():
        responses, fresh = response_study(probe, archived, ids)
        relations = geometry(probe, fresh, ids)
    compiler = semantics(probe, ids)
    print(
        alias,
        "archived",
        sum(len(b["rows"]) for b in responses["archived"]),
        "alignment",
        relations["arms"],
        "authorization",
        {
            k: (v["exact_trees"], v["curve"][0], v["protected_tokens_changed"])
            for k, v in compiler["arms"].items()
        },
        flush=True,
    )
    return {
        "revision": probe.revision,
        "responses": responses,
        "geometry": relations,
        "compiler": compiler,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--write", action="store_true")
    modes.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    source, digest = source_fixture()
    data = (
        json.dumps(
            {
                "format": "visuaml-functional-geometry-v1",
                "source_sha256": digest,
                "grid": GRID,
                "models": {a: evaluate(a, source["models"][a]) for a in MODELS},
            },
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n"
    )
    if args.write:
        OUT.write_text(data, encoding="utf-8", newline="\n")
    if args.reload:
        assert OUT.read_bytes() == data.encode()
        print(
            "Reproduced functional geometry, response intervals, and semantic controls."
        )


if __name__ == "__main__":
    main()
