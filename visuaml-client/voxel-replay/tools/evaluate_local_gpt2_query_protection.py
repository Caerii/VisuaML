"""Test whether query edits preserve GPT-2 behavior on unrelated prompts."""

from argparse import ArgumentParser
import json
from pathlib import Path

import torch

from evaluate_local_binding_adjoint import ANCHORS, token_ids
from evaluate_local_binding_interactions import Probe
from evaluate_local_gpt2_query_learning import (
    STEPS,
    jacobian,
    live_hidden,
    loss,
    margins,
    measure,
    prepare,
    prepare_rows,
    terminal,
    weighted_values,
)

OUT = (
    Path(__file__).resolve().parents[1]
    / "evidence"
    / "local-gpt2-query-protection.json"
)
RADII = (2.0, 8.0)
TOP = 8
PENALTY = 0.25
CALIBRATION = (
    "The capital of France is",
    "The opposite of hot is",
    "The cat sat on the",
    "She opened the book and began to",
    "The color of grass is",
    "One day has twenty four",
    "Fill the bottle with",
    "The wheel is part of the",
    "The sun rises in the",
    "The child drew a picture with a",
    "They took the train to",
    "Please turn off the",
)
HELD_OUT = (
    "The capital of Italy is",
    "The opposite of empty is",
    "The dog slept on the",
    "He unlocked the door with a",
    "A lemon is usually",
    "A week has seven",
    "The soup was served in a",
    "The guitar has six",
    "After sunset the sky grew",
    "The bird built its nest in a",
    "She packed her bag before the",
    "Please close the",
    "The painter mixed red with",
    "I'll reply when I have",
    "Before dinner everyone washed their",
    "A triangle has three",
    "The author published a new",
    "They went outside to see the",
)
ARMS = ("free", "fisher", "finite", "null", "random-null")


def hidden(probe, sample, shift):
    return terminal(probe, sample, weighted_values(sample, shift))


def protected_sample(probe, prompts, anchors):
    rows = probe.tokenizer(list(prompts), padding=True, return_tensors="pt")
    # The shared capture helper also accepts a zero readout for non-name prompts.
    placeholder = torch.zeros(len(prompts), 2, dtype=torch.long)
    return prepare_rows(probe, rows, placeholder, torch.zeros(len(prompts)), anchors)


def clean_distribution(probe, sample, vocab):
    with torch.no_grad():
        shape = sample.keys.shape[1:2] + sample.keys.shape[-1:]
        clean = live_hidden(probe, sample, torch.zeros(shape, dtype=torch.float64))
        return (clean @ vocab.T).log_softmax(-1)


def fisher_features(probe, sample, readouts, logp):
    direction = torch.zeros_like(sample.keys[:, :, 0]).requires_grad_()
    output = hidden(probe, sample, direction)
    logits = torch.einsum("bd,bkd->bk", output, readouts)
    pr = logp.exp()
    differences = logits[:, :-1] - logits[:, -1:]
    slopes = [
        torch.autograd.grad(
            differences[:, i].sum(), direction, retain_graph=i + 1 < TOP - 1
        )[0].flatten(1)
        for i in range(TOP - 1)
    ]
    # Use one token as a reference so a common logit shift is exactly invisible.
    slopes = torch.stack([*slopes, torch.zeros_like(slopes[0])], dim=1)
    centered = slopes - (pr[..., None] * slopes).sum(1, keepdim=True)
    return (centered * pr.sqrt()[..., None]).flatten(0, 1)


def fit(probe, sample, calibration, readouts, logp, fisher, forbidden, radius, arm):
    shape = sample.keys.shape[1:2] + sample.keys.shape[-1:]
    shift = torch.zeros(shape.numel(), dtype=torch.float64)
    history = []
    for _ in range(STEPS):
        shift.requires_grad_()
        query = shift.reshape(shape)
        main = loss(margins(probe, sample, query), sample.labels)
        objective = main
        if arm == "fisher":
            objective = objective + PENALTY * (fisher @ shift).square().sum() / (
                2 * len(logp)
            )
        if arm == "finite":
            candidate = torch.einsum(
                "bd,bkd->bk", hidden(probe, calibration, query), readouts
            )
            kl = (logp.exp() * (logp - candidate.log_softmax(-1))).sum(-1).mean()
            objective = objective + PENALTY * kl
        gradient = torch.autograd.grad(objective, shift)[0]
        with torch.no_grad():
            history.append(float(main))
            if forbidden is not None:
                gradient -= forbidden @ (forbidden.T @ gradient)
            shift = shift - radius * 0.15 * gradient / gradient.norm().clamp_min(1e-8)
            shift *= radius / shift.norm().clamp_min(radius)
    return shift.reshape(shape), history


@torch.no_grad()
def preservation(probe, sample, shift, vocab, baseline):
    updated = (live_hidden(probe, sample, shift) @ vocab.T).log_softmax(-1)
    drift = (baseline.exp() * (baseline - updated)).sum(-1)
    return {
        "mean_full_vocab_kl": float(drift.mean()),
        "per_prompt_full_vocab_kl": drift.tolist(),
        "max_full_vocab_kl": float(drift.max()),
        "top_token_changes": int((baseline.argmax(-1) != updated.argmax(-1)).sum()),
    }


def evaluate():
    probe = Probe("gpt2")
    probe.model.requires_grad_(False)
    vocab = probe.head.double()
    anchors = vocab[token_ids(probe, ANCHORS)]
    train = prepare(probe, "train", anchors)
    test = prepare(probe, "test", anchors)
    tangent = jacobian(probe, test)
    calibration, held_out = [
        protected_sample(probe, prompts, anchors) for prompts in (CALIBRATION, HELD_OUT)
    ]
    cal_vocab, held_vocab = [
        clean_distribution(probe, sample, vocab) for sample in (calibration, held_out)
    ]
    cal_top = cal_vocab.topk(TOP, dim=-1)
    readouts = vocab[cal_top.indices]
    logp = cal_top.values.log_softmax(-1)
    fisher = fisher_features(probe, calibration, readouts, logp)
    _, sigma, v = torch.linalg.svd(fisher, full_matrices=False)
    rank = int((sigma > sigma[0] * 1e-8).sum())
    assert rank <= len(CALIBRATION) * (TOP - 1)
    forbidden = v[:rank].T.contiguous()
    sketch = torch.randn(
        forbidden.shape,
        generator=torch.Generator().manual_seed(45),
        dtype=torch.float64,
    )
    random = torch.linalg.qr(sketch).Q
    shape = test.keys.shape[1:2] + test.keys.shape[-1:]
    zero = torch.zeros(shape, dtype=torch.float64)
    baseline = measure(probe, test, zero, anchors, tangent)
    result = {}
    for radius in RADII:
        settings = {}
        for arm in ARMS:
            locked = {"null": forbidden, "random-null": random}.get(arm)
            shift, trace = fit(
                probe, train, calibration, readouts, logp, fisher, locked, radius, arm
            )
            signal = fisher @ shift.flatten()
            if arm == "null":
                assert signal.abs().max() < 1e-7
            settings[arm] = {
                "norm": float(shift.norm()),
                "train_loss_trace": trace,
                "local_calibration_kl": float(signal.square().sum() / (2 * len(logp))),
                "target": measure(probe, test, shift, anchors, tangent),
                "calibration": preservation(
                    probe, calibration, shift, vocab, cal_vocab
                ),
                "held_out": preservation(probe, held_out, shift, vocab, held_vocab),
            }
        result[str(radius)] = settings
        print(f"Completed protected fitting at query norm {radius}.", flush=True)
    return {
        "format": "visuaml-local-gpt2-query-protection-v1",
        "revision": probe.revision,
        "calibration_prompts": CALIBRATION,
        "held_out_prompts": HELD_OUT,
        "target_test_rows": len(test.labels),
        "top": TOP,
        "forbidden_rank": rank,
        "steps": STEPS,
        "penalty": PENALTY,
        "baseline": baseline,
        "budgets": result,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    result = evaluate()
    rendered = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.write:
        OUT.write_text(rendered, encoding="utf-8", newline="\n")
    if args.reload:
        assert json.loads(OUT.read_bytes()) == json.loads(rendered)
        print("Reproduced protected query fitting and held-out full-vocabulary audits.")
    for radius, arms in result["budgets"].items():
        print(
            radius,
            {
                name: (arm["target"]["loss"], arm["held_out"]["mean_full_vocab_kl"])
                for name, arm in arms.items()
            },
            flush=True,
        )


if __name__ == "__main__":
    main()
