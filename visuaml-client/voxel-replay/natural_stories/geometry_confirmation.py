"""A prospective audit of bounded affine certificates and nonlinear geometry."""

from argparse import ArgumentParser
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path

from huggingface_hub import hf_hub_download
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from scipy.optimize import minimize
from scipy.special import expit

from tools.evaluate_predictive_reachability import solve

from .common import CHECKPOINTS, digest, save

DISTIL = ("distilgpt2", "2290a62682d06624634c1f46a6ad5be0f47f38aa")
FAMILIES = {
    "instruments": [("piano", "violin"), ("guitar", "drums"), ("violin", "piano")],
    "sports": [("soccer", "tennis"), ("baseball", "hockey"), ("hockey", "golf")],
    "materials": [("wood", "steel"), ("glass", "stone"), ("plastic", "paper")],
    "seasons": [("summer", "winter"), ("spring", "autumn"), ("winter", "summer")],
}
PAIRED_FAMILIES = {
    "colors": [("red", "white"), ("blue", "green"), ("black", "yellow")],
    "shapes": [("circle", "square"), ("triangle", "circle"), ("square", "rectangle")],
    "drinks": [("water", "coffee"), ("juice", "tea"), ("coffee", "milk")],
    "animals": [("cat", "dog"), ("horse", "bear"), ("dog", "fish")],
}
TEMPLATES = (
    "Remember the {family} entry: {value}. The recorded entry is",
    "The catalog lists {value} in the {family} category. Its entry is",
)
CALIBRATION = (0.4, 0.9, 1.4)
CONFIRMATION = (0.65, 1.15, 1.65)


@contextmanager
def at(block, fn):
    handle = block.register_forward_pre_hook(fn)
    try:
        yield
    finally:
        handle.remove()


def capture(model, ids, block):
    saved = []

    def record(_, args):
        saved.append(args[0][0, -1].detach())

    with torch.no_grad(), at(block, record):
        model.base_model(input_ids=ids, use_cache=False)
    return saved[0]


def hidden(model, ids, block=None, change=None):
    if block is None:
        return model.base_model(input_ids=ids, use_cache=False).last_hidden_state[0, -1]

    def edit(_, args):
        value = args[0].clone()
        value[0, -1] += change
        return (value, *args[1:])

    with at(block, edit):
        return hidden(model, ids)


def certificate(head, h, donor, target, seed):
    rng = torch.Generator().manual_seed(seed)
    vectors = torch.column_stack(
        (donor - h, torch.randn(h.numel(), 2, generator=rng).to(h))
    )
    b = torch.linalg.qr(vectors.double()).Q
    w = head.double()
    logits = (w @ h.double()).cpu().numpy()
    slope = (w @ b).cpu().numpy()
    a = slope[target] - slope
    gaps = logits - logits[target] + 0.02
    gaps[target] = 0
    rival = np.flatnonzero(np.arange(len(gaps)) != target)
    active = set(rival[np.argsort(gaps[rival])[-8:]].tolist())
    box = 16.0
    for _ in range(64):
        ids = sorted(active)
        coeff = np.vstack((a[ids], np.eye(3), -np.eye(3)))
        rhs = np.r_[gaps[ids], -np.full(6, box)]
        proof = solve(coeff, rhs)
        if proof["infeasible"]:
            dual = np.array(proof["farkas"])
            assert np.min(dual) >= 0 and np.max(abs(coeff.T @ dual)) < 1e-8
            assert rhs @ dual > 1e-8
            break
        candidate = np.array(proof["solution"])
        violating = int(np.argmax(gaps - a @ candidate))
        if gaps[violating] - a[violating] @ candidate < 1e-7:
            native = (
                head
                @ (h.double() + b @ torch.tensor(candidate, device=h.device)).float()
            )
            assert int(native.argmax()) == target
            break
        active.add(violating)
    else:
        raise ValueError("Affine certificate cutting-plane budget exhausted")
    return {
        "coefficient_box": box,
        "token_ids": ids,
        "A": coeff.tolist(),
        "bounds": rhs.tolist(),
        "target": target,
        "proof": proof,
    }


def nonlinear(model, ids, donor_ids, target, level, family, name, rival_token=None):
    block = model.base_model.h[level]
    head = model.get_output_embeddings().weight.detach()
    delta = capture(model, donor_ids, block) - capture(model, ids, block)
    with torch.no_grad():
        clean = head @ hidden(model, ids)
        order = clean.topk(2).indices.tolist()
        rival = (
            rival_token
            if rival_token is not None
            else next(k for k in order if k != target)
        )
        margin = float(clean[target] - clean[rival])
        confidence = float(clean.softmax(0)[target])
        w = head[target] - head[rival]
    zero = torch.zeros_like(delta, requires_grad=True)
    grad = torch.autograd.grad(w @ hidden(model, ids, block, zero), zero)[0]
    norm = delta.norm()
    slope = float(grad @ delta)
    angle = float(slope / (grad.norm() * norm).clamp_min(1e-12))
    points = []
    with torch.no_grad():
        step = 0.01
        fp = float(w @ hidden(model, ids, block, step * delta))
        fm = float(w @ hidden(model, ids, block, -step * delta))
        fd = (fp - fm) / (2 * step)
        for gain in (*CALIBRATION, *CONFIRMATION):
            value = head @ hidden(model, ids, block, gain * delta)
            observed = float(value[target] - value[rival])
            points.append(
                {
                    "gain": gain,
                    "calibration": gain in CALIBRATION,
                    "margin": observed,
                    "linear": margin + gain * slope,
                    "winner": int(value.argmax()) == target,
                }
            )
    return {
        "family": family,
        "checkpoint": name,
        "block": level,
        "block_fraction": level / len(model.base_model.h),
        "margin": margin,
        "confidence": confidence,
        "direction_norm": float(norm),
        "directional_slope": slope,
        "alignment_cosine": angle,
        "central_difference_slope": fd,
        "points": points,
    }


def compare(rows, checkpoint, families):
    values = []
    for row in rows:
        for p in row["points"]:
            values.append((row, p))
    result = []
    for held in families:
        train = [
            (r, p)
            for r, p in values
            if r["family"] != held and r["checkpoint"] == "gpt2" and p["calibration"]
        ]
        test = [
            (r, p)
            for r, p in values
            if r["family"] == held
            and r["checkpoint"] == checkpoint
            and not p["calibration"]
        ]

        def encode(items, geometric):
            x = [
                [
                    r["margin"],
                    r["confidence"],
                    r["direction_norm"],
                    r["block_fraction"],
                    p["gain"],
                ]
                + (
                    [r["directional_slope"], r["alignment_cosine"], p["linear"]]
                    if geometric
                    else []
                )
                for r, p in items
            ]
            y = [p["margin"] > 0 for _, p in items]
            return np.array(x), np.array(y, dtype=float)

        losses = {}
        for geom in (False, True):
            x, y = encode(train, geom)
            z, truth = encode(test, geom)
            mean, std = x.mean(0), x.std(0).clip(1e-8)
            a = np.column_stack((np.ones(len(x)), (x - mean) / std))
            b = np.column_stack((np.ones(len(z)), (z - mean) / std))

            def obj(w):
                logits = a @ w
                return float(
                    np.mean(np.logaddexp(0, logits) - y * logits)
                    + 0.03 * (w[1:] @ w[1:])
                )

            fit = minimize(obj, np.zeros(a.shape[1]), method="BFGS")
            if not fit.success:
                raise ValueError(fit.message)
            losses["geometry" if geom else "simple"] = float(
                np.mean((expit(b @ fit.x) - truth) ** 2)
            )
        cal_error = max(abs(p["margin"] - p["linear"]) for _, p in train)
        prospective = [p for _, p in test if abs(p["linear"]) > cal_error]
        losses.update(
            {
                "observations": len(test),
                "positive_margins": sum(p["margin"] > 0 for _, p in test),
                "clean_positive_margins": sum(r["margin"] > 0 for r, _ in test),
                "native_top_one": sum(p["winner"] for _, p in test),
                "cross_context_sample_error_bound": cal_error,
                "linear_predictions_beyond_sample_error": len(prospective),
                "linear_wrong_beyond_sample_error": sum(
                    (p["margin"] > 0) != (p["linear"] > 0) for p in prospective
                ),
                "max_held_out_approximation_error": max(
                    abs(p["linear"] - p["margin"]) for _, p in test
                ),
            }
        )
        result.append({"held_out_family": held, **losses})
    return result


def run(output, device, paired=False):
    torch.set_num_threads(4)
    rows, certificates, revisions = [], [], {}
    families = PAIRED_FAMILIES if paired else FAMILIES
    for alias, (repo, revision) in (
        ("gpt2", CHECKPOINTS["gpt2"][:2]),
        ("distilgpt2", DISTIL),
    ):
        weights = Path(
            hf_hub_download(
                repo, "model.safetensors", revision=revision, local_files_only=True
            )
        )
        tok = AutoTokenizer.from_pretrained(weights.parent, local_files_only=True)
        model = (
            AutoModelForCausalLM.from_pretrained(
                weights.parent, local_files_only=True, dtype=torch.float32
            )
            .eval()
            .to(device)
        )
        model.requires_grad_(False)
        revisions[alias] = {"revision": revision, "weights_sha256": digest(weights)}
        head = model.get_output_embeddings().weight.detach()
        for family, pairs in families.items():
            for a, b in pairs:
                for text in TEMPLATES:
                    clean = text.format(family=family, value=a)
                    donor = text.format(family=family, value=b)
                    ids, alt = (
                        torch.tensor([tok.encode(v)], device=device)
                        for v in (clean, donor)
                    )
                    complete = tok.encode(clean + " " + b)
                    if complete[:-1] != ids[0].tolist():
                        raise ValueError("Target is not one stable token")
                    target = complete[-1]
                    rival = None
                    if paired:
                        alternative = tok.encode(clean + " " + a)
                        if alternative[:-1] != ids[0].tolist():
                            raise ValueError("Task rival is not a stable token")
                        rival = alternative[-1]
                    seed = int.from_bytes(
                        sha256(f"{family}/{a}/{b}".encode()).digest()[:4], "little"
                    )
                    with torch.no_grad():
                        certificate_row = certificate(
                            head, hidden(model, ids), hidden(model, alt), target, seed
                        )
                    certificates.append(
                        {"checkpoint": alias, "family": family, **certificate_row}
                    )
                    for level in (1, len(model.base_model.h) - 2):
                        rows.append(
                            nonlinear(
                                model, ids, alt, target, level, family, alias, rival
                            )
                        )
        print("geometry", alias, flush=True)
    save(
        output,
        {
            "checkpoints": revisions,
            "nonlinear": rows,
            "affine": certificates,
            "rival_rule": "declared task alternative"
            if paired
            else "strongest clean alternative",
            "held_out": {alias: compare(rows, alias, families) for alias in revisions},
        },
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--task-pair", action="store_true")
    args = p.parse_args()
    run(args.output, args.device, args.task_pair)
