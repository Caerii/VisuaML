"""Replay developmental checkpoints, freeze forecasts and evaluate new architectures."""

from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from evaluate_scope_development import (
    ADDRESSES,
    Control,
    DEPTH,
    examples,
    measure,
    solve_symbolic,
    symbolic,
    verify,
)

EARLY, FINAL, BATCH = 30, 480, 64
ADMISSIBLE = 0.10


def write(output, data):
    output.write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    return sha256(output.read_bytes()).hexdigest()


def cohort(seed, n, split):
    data = examples(np.random.default_rng(seed), n, split)
    assert torch.equal(symbolic(data[0]), data[1])
    return data


@torch.no_grad()
def loss(model, data):
    return float(F.cross_entropy(model(data[0])[0], data[1]))


def descriptors(model, train, dev, seen):
    scope = measure(model, dev)
    params = sum(p.numel() for p in model.parameters())
    mac = sum(
        m.in_features * m.out_features
        for m in model.modules()
        if isinstance(m, nn.Linear)
    )
    conventional = [
        loss(model, train),
        loss(model, dev),
        scope["accuracy"],
        float(params),
        float(seen * mac),
    ]
    spectrum = [scope["scope_effective_rank"]]
    mechanism = [
        scope[k]
        for k in (
            "scope_accuracy",
            "binding_accuracy",
            "scope_separation_norm",
            "scope_interchange_log_hold_delta",
            "matched_log_hold_delta",
        )
    ]
    return {
        "conventional": conventional,
        "spectral": conventional + spectrum,
        "geometry": conventional + spectrum + mechanism,
    }


def load_archive(path, evidence):
    provenance = json.loads(evidence.read_text())["development"]["runs"]
    rows = []
    for run, history in provenance.items():
        seed, arm = run.split("/")
        seed = int(seed)
        train = cohort(seed, 8192, "train")
        dev = cohort(seed + 94319, 1024, "composition")
        future = cohort(seed + 143319, 2048, "long")
        model = Control(arm)
        trajectory = {}
        for stage, record in history.items():
            file = path / f"scope-{arm}-{seed}-{stage}.npz"
            assert sha256(file.read_bytes()).hexdigest() == record["checkpoint_sha256"]
            with np.load(file, allow_pickle=False) as weights:
                model.load_state_dict(
                    {k: torch.from_numpy(weights[k]) for k in weights.files}
                )
            trajectory[stage] = {
                "novel_development": measure(model, dev),
                "new_depth_generalization": measure(model, future),
                "features": descriptors(model, train, dev, int(stage) * BATCH),
                "sha256": record["checkpoint_sha256"],
            }
        rows.append(
            {
                "seed": seed,
                "arm": arm,
                "longitudinal": trajectory,
                "features": trajectory[str(EARLY)]["features"],
                "label": trajectory[str(FINAL)]["new_depth_generalization"][
                    "authorized_exact"
                ],
            }
        )
    return rows


def forecast(train, rows, method):
    x = np.array([r["features"][method] for r in train])
    y = np.array([r["label"] for r in train])
    center = x.mean(0)
    scale = np.maximum(x.std(0), 1e-8)
    z = (x - center) / scale
    # Unseen scale components have no fitted support and receive zero coefficient.
    beta = np.linalg.solve(z.T @ z + np.eye(z.shape[1]) * 5, z.T @ (y - y.mean()))
    a = np.array([r["features"][method] for r in rows])
    return np.clip((a - center) / scale @ beta + y.mean(), 0, 1)


def leave_seed_and_arm(archive):
    out = {}
    for method in ("conventional", "spectral", "geometry"):
        predicted = []
        for row in archive:
            train = [
                r
                for r in archive
                if r["seed"] != row["seed"] and r["arm"] != row["arm"]
            ]
            p = float(forecast(train, [row], method)[0])
            predicted.append(
                {
                    "seed": row["seed"],
                    "arm": row["arm"],
                    "estimate": p,
                    "actual": row["label"],
                    "error": abs(row["label"] - p),
                }
            )
        out[method] = {
            "rows": predicted,
            "mae": float(np.mean([r["error"] for r in predicted])),
        }
    return out


class Candidate(Control):
    def __init__(self, arm, aligned, local):
        super().__init__(arm)
        self.aligned = aligned
        self.local = local
        if local:
            mask = torch.zeros_like(self.reference.weight)
            features_per_slot = self.embedding.embedding_dim
            for i in range(len(mask)):
                slot = i * ADDRESSES // len(mask)
                mask[i, slot * features_per_slot : (slot + 1) * features_per_slot] = 1
                mask[i, -features_per_slot:] = 1
            self.register_buffer("reference_mask", mask, persistent=False)
        if aligned:
            # Make the initial scope readout address a small, declared subspace.
            with torch.no_grad():
                self.scope_probe.weight.zero_()
                self.scope_probe.weight[:, :DEPTH].copy_(torch.eye(DEPTH))

    def reference_features(self, x):
        if not self.local:
            return super().reference_features(x)
        # Each local feature sees the query and exactly one table slot.
        return F.linear(
            x, self.reference.weight * self.reference_mask, self.reference.bias
        )


def optimize(model, opt, train, selection):
    start = perf_counter()
    for ix in selection:
        x, y, addr, scope = (v[ix] for v in train)
        logits, s, a, _ = model(x)
        objective = F.cross_entropy(logits, y)
        aux = F.cross_entropy(a, addr) + F.binary_cross_entropy_with_logits(
            s, scope.float()
        )
        opt.zero_grad(set_to_none=True)
        (objective + aux * (0.5 if model.arm == "modular" else 0)).backward()
        opt.step()
    return perf_counter() - start


def synthesize(
    archive, directory, seeds=(18113, 28051, 43217), structure_controls=False
):
    directory.mkdir(parents=True, exist_ok=True)
    configs = list(product(("dense", "modular"), (False, True), (False, True)))
    candidates = []
    for seed in seeds:
        train = cohort(seed, 8192, "train")
        dev = cohort(seed + 15, 1024, "composition")
        sample = np.random.default_rng(seed + 37).integers(
            0, len(train[0]), (FINAL, BATCH)
        )
        for arm, aligned, local in configs:
            torch.manual_seed(seed)
            model = Candidate(arm, aligned, local)
            opt = torch.optim.AdamW(model.parameters(), lr=0.003)
            elapsed = optimize(model, opt, train, sample[:EARLY])
            features = descriptors(model, train, dev, EARLY * BATCH)
            candidates.append(
                (
                    {
                        "seed": seed,
                        "arm": arm,
                        "aligned": aligned,
                        "slot_local": local,
                        "features": features,
                        "early_seconds": elapsed,
                    },
                    model,
                    opt,
                    train,
                    sample[EARLY:],
                )
            )
    first = [x[0] for x in candidates]
    scores = {
        k: forecast(archive, first, k).tolist()
        for k in ("conventional", "spectral", "geometry")
    }
    picks = {}
    for seed in seeds:
        ix = [i for i, r in enumerate(first) if r["seed"] == seed]
        motif = [i for i in ix if first[i]["arm"] == "modular" and first[i]["aligned"]]
        picks[seed] = {
            "random": int(np.random.default_rng(seed + 789).choice(ix)),
            "validation": min(
                ix, key=lambda i: first[i]["features"]["conventional"][1]
            ),
            "motif": max(motif, key=lambda i: scores["geometry"][i]),
            **{k: max(ix, key=lambda i: p[i]) for k, p in scores.items()},
        }
        if structure_controls:
            picks[seed]["motif_prior_only"] = int(
                np.random.default_rng(seed + 583).choice(motif)
            )
            picks[seed]["motif_prior_validation"] = min(
                motif, key=lambda i: first[i]["features"]["conventional"][1]
            )
    # No final examples have been generated and no candidate has crossed step 30.
    frozen = directory / "frozen-architecture-choices.json"
    digest = write(frozen, {"records": first, "scores": scores, "choices": picks})
    results = []
    for desc, model, opt, train, tail in candidates:
        seed = desc["seed"]
        elapsed = optimize(model, opt, train, tail)
        domains = {
            split: measure(model, cohort(seed + after, 2048, split))
            for split, after in (("long", 281), ("binding", 483), ("composition", 773))
        }
        path = directory / f"candidate-{len(results):02d}.npz"
        np.savez(path, **{k: v.detach().numpy() for k, v in model.state_dict().items()})
        results.append(
            {
                "seed": seed,
                "final": domains,
                "final_seconds": elapsed,
                "checkpoint_sha256": sha256(path.read_bytes()).hexdigest(),
            }
        )
    summary = {}
    actual = np.array([r["final"]["long"]["authorized_exact"] for r in results])
    for label in next(iter(picks.values())):
        ix = [p[label] for p in picks.values()]
        summary[label] = {
            "mean_authorized_exact": float(actual[ix].mean()),
            "chosen": ix,
            "independent_binding_exact": float(
                np.mean(
                    [results[i]["final"]["binding"]["authorized_exact"] for i in ix]
                )
            ),
        }
    return {
        "frozen_sha256": digest,
        "plan": json.loads(frozen.read_text()),
        "results": results,
        "selection": summary,
        "prospective_mae": {
            k: float(np.abs(v - actual).mean()) for k, v in scores.items()
        },
    }


def proposal_inputs(inputs, feature):
    x = torch.as_tensor(inputs).long()
    base = F.one_hot(x, 8).float().flatten(1)
    if feature == "zero":
        z = torch.zeros(len(x), 8)
    else:
        ids = (x[:, 0] + x[:, 2 if feature == "irrelevant" else 1]) % 8
        z = F.one_hot(ids, 8).float()
    return base, z


class Proposer(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Parameter(torch.tensor(0.0))
        self.heads = nn.ModuleList(
            nn.Sequential(nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 8))
            for _ in range(2)
        )

    def forward(self, base, z, factor):
        f = self.gate.sigmoid() if factor is None else factor
        x = torch.cat((base, z * f), 1)
        return [m(x) for m in self.heads]


def motif_trials():
    budgets = (48, 64, 96, 128, 176, 224, 256, 320, 384)
    arms = (
        "zero",
        "irrelevant",
        "fixed",
        "handcrafted",
        "scaled",
        "temporary",
        "annealed",
        "learned",
        "removed",
        "distill",
        "transfer",
    )
    records = []
    for seed in (19329, 21087, 48271):
        group = np.array(list(product(range(8), repeat=3)))
        r = np.random.default_rng(seed)
        r.shuffle(group)
        train, test = group[:384], group[384:]
        shifted = test[(test[:, 0] - test[:, 2]) % 8 < 4]
        if len(shifted) < 8:
            raise ValueError("Shifted confirmation split too small")
        for arm in arms:
            for budget in budgets:
                torch.manual_seed(seed)
                start = perf_counter()
                m = Proposer()
                opt = torch.optim.AdamW(m.parameters(), lr=0.01, weight_decay=0.01)
                x = train[:budget]
                y = torch.tensor([solve_symbolic(r) for r in x])
                feat = arm if arm in ("zero", "irrelevant") else "fixed"
                base, z = proposal_inputs(x, feat)
                # Equal examples and update schedule, including conventional pretraining.
                validation = []
                for step in range(120):
                    if arm == "transfer" and step < 30:
                        out = m(base, z, 0.0)
                        targets = (y + 3) % 8
                    else:
                        f = {
                            "zero": 0.0,
                            "scaled": 0.35,
                            "temporary": float(step < 35),
                            "annealed": max(0.0, 1 - step / 85),
                            "removed": float(step < 90),
                            "learned": None,
                            "distill": float(step < 40),
                            "transfer": 0.0,
                        }.get(arm, 1.0)
                        out = m(base, z, f)
                        targets = y
                    objective = sum(
                        F.cross_entropy(o, targets[:, i]) for i, o in enumerate(out)
                    )
                    if arm == "distill":
                        # Stop-gradient teacher provides the same model's motif-on soft targets.
                        with torch.no_grad():
                            teacher = m(base, z, 1.0)
                        student = m(base, z, 0.0)
                        objective = objective + 0.4 * sum(
                            F.kl_div(
                                o.log_softmax(1), t.softmax(1), reduction="batchmean"
                            )
                            for o, t in zip(student, teacher, strict=True)
                        )
                    opt.zero_grad(set_to_none=True)
                    objective.backward()
                    opt.step()
                    if step in (29, 59, 89, 119):
                        validation.append(float(objective.detach()))
                elapsed = perf_counter() - start
                result = []
                verify_seconds = 0.0
                inference_seconds = 0.0
                for cases in (test, shifted):
                    start = perf_counter()
                    b, v = proposal_inputs(cases, feat)
                    f = {
                        "zero": 0.0,
                        "scaled": 0.35,
                        "temporary": 0.0,
                        "annealed": 0.0,
                        "removed": 0.0,
                        "learned": None,
                        "distill": 0.0,
                        "transfer": 0.0,
                    }.get(arm, 1.0)
                    with torch.no_grad():
                        prediction = torch.stack(
                            [o.argmax(1) for o in m(b, v, f)], 1
                        ).tolist()
                    inference_seconds += perf_counter() - start
                    start = perf_counter()
                    result.append(
                        float(
                            np.mean(
                                [
                                    verify(row, p)
                                    for row, p in zip(cases, prediction, strict=True)
                                ]
                            )
                        )
                    )
                    verify_seconds += perf_counter() - start
                records.append(
                    {
                        "seed": seed,
                        "arm": arm,
                        "examples": budget,
                        "rates": result,
                        "train_seconds": elapsed,
                        "inference_seconds": inference_seconds,
                        "verification_seconds": verify_seconds,
                        "loss_trace": validation,
                        "output_gate": float(m.gate.detach().sigmoid()),
                        "gradient_batches": 120,
                        "distillation_extra_forward": arm == "distill",
                    }
                )
        # A handcrafted equivalent is an identity control under matched init.
        for budget in budgets:
            by = {
                r["arm"]: r
                for r in records
                if r["seed"] == seed and r["examples"] == budget
            }
            assert by["handcrafted"]["rates"] == by["fixed"]["rates"]
    threshold = {}
    for arm in arms:
        threshold[arm] = {}
        for seed in (19329, 21087, 48271):
            passed = [
                r
                for r in records
                if r["arm"] == arm
                and r["seed"] == seed
                and min(r["rates"]) >= ADMISSIBLE
            ]
            threshold[arm][seed] = next((r["examples"] for r in passed), None)
    return {
        "threshold": ADMISSIBLE,
        "first_tested_budget": threshold,
        "records": records,
    }


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("checkpoints", "archive_evidence", "directory", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--second-cohort", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(2)
    archived = load_archive(a.checkpoints, a.archive_evidence)
    print("60 checkpoints replayed", flush=True)
    if a.second_cohort:
        write(
            a.output,
            synthesize(archived, a.directory, (61331, 71939, 82721, 99079), True),
        )
        raise SystemExit(0)
    development = leave_seed_and_arm(archived)
    nas = synthesize(archived, a.directory)
    print("architecture forecasts frozen and tested", flush=True)
    write(
        a.output,
        {
            "archive": archived,
            "development": development,
            "synthesis": nas,
            "motif": motif_trials(),
        },
    )
