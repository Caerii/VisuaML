"""Generate RT-blind, leave-one-story-out native predictions and controls."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .backend import Backend
from .common import (
    ATOL,
    CHECKPOINTS,
    DRAWS,
    TAIL,
    WINDOW,
    digest,
    key,
    read,
    save,
    snapshot,
)


def batches(rows, alias, limit):
    groups = defaultdict(list)
    for i, row in rows:
        groups[row["models"][alias]["n"]].append((i, row))
    for n, items in sorted(groups.items()):
        for start in range(0, len(items), limit):
            yield n, items[start : start + limit]


def basis(delta, grad, story, held):
    use = story != held
    d, g = delta[use].double(), grad[use].double()
    d_unit = d / d.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    _, s, axes = torch.linalg.svd(d_unit, full_matrices=False)
    moment = d.T @ g / len(d)
    eigen, evec = torch.linalg.eigh((moment + moment.T) * 0.5)
    a, b = axes[:4].T.contiguous(), evec[:, -4:].contiguous()
    err = max(float((v.T @ v - torch.eye(4)).abs().max()) for v in (a, b))
    return (
        a.float(),
        b.float(),
        {
            "training_rows": int(use.sum()),
            "rank": 4,
            "singular_values": s[:8].tolist(),
            "top_eigenvalues": eigen[-8:].tolist(),
            "orthogonality_error": err,
        },
    )


def previous(backend, rows, alias, limit):
    by_count = defaultdict(list)
    for i, r in enumerate(rows):
        x = r["models"][alias]
        by_count[x["previous_n"]].append((i, x["previous"]))
    out = {}
    with torch.no_grad():
        for count, group in by_count.items():
            for start in range(0, len(group), limit):
                slab = group[start : start + limit]
                ids = backend.tensor([r[1] for r in slab])
                h, _ = backend.forward(ids, count)
                nll = backend.nll(backend.logp(h), ids[:, WINDOW:]).sum(-1).tolist()
                out.update({i: value for (i, _), value in zip(slab, nll, strict=True)})
    return out


def params(backend, rows, alias, limit):
    delta, grad = {}, {}
    for n, slab in batches(enumerate(rows), alias, limit):
        c = backend.tensor([r["models"][alias]["clean"] for _, r in slab])
        d = backend.tensor([r["models"][alias]["donor"] for _, r in slab])
        with torch.no_grad():
            ct, ch = backend.capture(c, n)
            dt, dh = backend.capture(d, n)
            lp = backend.logp(ch[:, WINDOW - 1])
            dp = backend.logp(dh[:, WINDOW - 1])
        a = backend.gradient(ct, lp, dp)
        b = backend.gradient(dt, dp, lp)
        dif = (dt.hidden[:, WINDOW - 1] - ct.hidden[:, WINDOW - 1]).cpu()
        gradients = ((a - b) * 0.5).cpu()
        delta.update({i: v for (i, _), v in zip(slab, dif, strict=True)})
        grad.update({i: v for (i, _), v in zip(slab, gradients, strict=True)})
    print(alias, "fit tensors", len(delta), flush=True)
    return torch.stack([delta[i] for i in range(len(rows))]), torch.stack(
        [grad[i] for i in range(len(rows))]
    )


def match(direction, dose):
    raw = direction.norm(dim=-1)
    eligible = (dose <= 1e-12) | (raw > 1e-12)
    scaled = direction * (dose / raw.clamp_min(1e-12))[:, None]
    scaled[dose <= 1e-12] = 0
    torch.testing.assert_close(
        scaled[eligible].norm(dim=-1), dose[eligible], atol=ATOL, rtol=2e-5
    )
    return scaled, eligible


@torch.no_grad()
def evaluate(backend, rows, alias, delta, grad, prev, limit):
    output = []
    fitted = {}
    attest = {
        "same_state": 0,
        "embedding": 0,
        "earlier_prefix": 0,
        "cleanup": 0,
        "later_subtoken_changes": 0,
    }
    stories = torch.tensor([r["story"] for r in rows])
    for held in sorted(stories.unique().tolist()):
        u, v, fit = basis(delta, grad, stories, held)
        u, v = u.to(backend.device), v.to(backend.device)
        pool = torch.where(stories != held)[0]
        fitted[held] = fit
        for n, slab in batches(
            ((i, r) for i, r in enumerate(rows) if r["story"] == held), alias, limit
        ):
            c = backend.tensor([r["models"][alias]["clean"] for _, r in slab])
            d = backend.tensor([r["models"][alias]["donor"] for _, r in slab])
            targets = c[:, WINDOW:]
            assert torch.equal(c[:, -(TAIL + n) :], d[:, -(TAIL + n) :])
            tape, ch = backend.capture(c, n)
            donor, dh = backend.capture(d, n)
            cl = backend.logp(ch[:, WINDOW - 1 : WINDOW - 1 + n])
            dl = backend.logp(dh[:, WINDOW - 1 : WINDOW - 1 + n])
            diff = donor.hidden[:, WINDOW - 1] - tape.hidden[:, WINDOW - 1]
            ref = (diff @ u) @ u.T
            oa = (diff @ v) @ v.T
            residual = diff - ref
            torch.testing.assert_close(ref + residual, diff, atol=ATOL, rtol=0)
            fit["max_decomposition_residual"] = max(
                fit.get("max_decomposition_residual", 0),
                float((ref + residual - diff).abs().max()),
            )
            dose = ref.norm(dim=-1)
            main, valid = match(oa, dose)
            true_first = dl[:, 0]
            outputs = {}
            norms = {}

            def result(logp):
                per = backend.nll(logp, targets)
                return {
                    "bits": per.sum(-1).tolist(),
                    "parts": per.tolist(),
                    "donor_kl": backend.kl(true_first, logp[:, 0]).tolist(),
                    "clean_kl": backend.kl(cl[:, 0], logp[:, 0]).tolist(),
                }

            def edit(name, amount, start=tape):
                value = backend.logp(start.terminal(amount))
                outputs[name] = result(value)
                norms[name] = amount.norm(dim=-1).tolist()

            outputs["clean"] = result(cl)
            outputs["donor"] = result(dl)
            zero = torch.zeros_like(diff)
            # The target-context and donor last prefix tokens are literally identical.
            embedded = backend.model.get_input_embeddings()
            embedding_delta = embedded(d[:, WINDOW - 1]) - embedded(c[:, WINDOW - 1])
            assert torch.count_nonzero(embedding_delta) == 0
            same, past = backend.forward(c, n, delta=zero)
            sham, sham_past = backend.forward(c, n, embedding=embedding_delta)
            torch.testing.assert_close(same, tape.terminal(), atol=0, rtol=0)
            torch.testing.assert_close(sham, same, atol=0, rtol=0)
            torch.testing.assert_close(sham_past, past, atol=0, rtol=0)
            outputs["same_state"] = result(backend.logp(same))
            outputs["embedding_sham"] = result(backend.logp(sham))
            attest["same_state"] += len(slab)
            attest["embedding"] += len(slab)
            edit("full", diff)
            edit("svd", ref)
            edit("output_native", oa)
            edit("remainder", residual)
            edit("output", main)
            local, _ = backend.forward(c[:, WINDOW - TAIL :], n, local=True)
            outputs["local_context"] = result(backend.logp(local))
            edit("rescue", -main, donor)
            iso, structured = [], []
            structured_meta = []
            for draw in range(DRAWS):
                # Each draw is item-stable, independent of padding and batch size.
                random = torch.from_numpy(
                    np.stack(
                        [
                            np.random.default_rng(
                                key("iso", alias, r["id"], draw)
                            ).standard_normal(diff.shape[-1], dtype=np.float32)
                            for _, r in slab
                        ]
                    )
                ).to(backend.device)
                chosen = [
                    int(pool[key("train-direction", alias, r["id"], draw) % len(pool)])
                    for _, r in slab
                ]
                dir_ = delta[chosen].to(backend.device)
                a, aok = match(random, dose)
                b, bok = match(dir_, dose)
                valid &= aok & bok
                iso.append(result(backend.logp(tape.terminal(a))))
                structured.append(result(backend.logp(tape.terminal(b))))
                structured_meta.append(chosen)
                if draw == 0:
                    edit("rescue_random", a, donor)
                    # Two frozen damage doses supplement the matched primary comparison.
                    edit("isotropic_half", a * 0.5)
                    edit("isotropic_double", a * 2)
            states = tape.states(main)
            torch.testing.assert_close(
                states[:, : WINDOW - 1], ch[:, : WINDOW - 1], atol=ATOL, rtol=0
            )
            live, earlier = backend.forward(c, n, delta=main)
            torch.testing.assert_close(
                live, states[:, WINDOW - 1 : WINDOW - 1 + n], atol=ATOL, rtol=0
            )
            torch.testing.assert_close(earlier, past, atol=ATOL, rtol=0)
            if n > 1:
                after = backend.logp(live)[:, 1:]
                attest["later_subtoken_changes"] += int(
                    ((after - cl[:, 1:]).abs().amax((1, 2)) > ATOL).sum()
                )
            clean_after, _ = backend.forward(c, n)
            torch.testing.assert_close(clean_after, same, atol=0, rtol=0)
            attest["cleanup"] += len(slab)
            attest["earlier_prefix"] += len(slab)
            for j, (i, row) in enumerate(slab):
                arms = {
                    name: {k: v[j] for k, v in vals.items()}
                    for name, vals in outputs.items()
                }
                arms["isotropic"] = {
                    k: [x[k][j] for x in iso] for k in ("bits", "donor_kl", "clean_kl")
                }
                arms["structured"] = {
                    k: [x[k][j] for x in structured]
                    for k in ("bits", "donor_kl", "clean_kl")
                }
                output.append(
                    {
                        "id": row["id"],
                        "story": held,
                        "zone": row["zone"],
                        "n": n,
                        "previous_clean_bits": prev[i],
                        "matched": bool(valid[j]),
                        "dose": float(dose[j]),
                        "norms": {a: x[j] for a, x in norms.items()},
                        "structured_sources": [
                            rows[x[j]]["id"] for x in structured_meta
                        ],
                        "arms": arms,
                    }
                )
        print(alias, "predicted holdout story", held, flush=True)
    return output, fitted, attest


def run(directory, alias, device, limit):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    manifest = directory / "manifest.json.gz"
    rows = read(manifest)["rows"]
    backend = Backend(alias, device)
    deltas, gradient = params(backend, rows, alias, limit)
    prev = previous(backend, rows, alias, limit)
    output, fitted, attest = evaluate(
        backend, rows, alias, deltas, gradient, prev, limit
    )
    weights = snapshot(alias)
    save(
        directory / f"native-{alias}.json.gz",
        {
            "checkpoint": CHECKPOINTS[alias],
            "device": str(device),
            "dtype": "float32",
            "batch_limit": limit,
            "manifest_sha256": digest(manifest),
            "draws_per_matched_control": DRAWS,
            "checkpoint_files": {
                p.name: digest(p)
                for p in sorted(weights.iterdir())
                if p.suffix in {".json", ".safetensors", ".txt"}
            },
            "folds": fitted,
            "checks": attest,
            "rows": output,
        },
    )
    print(alias, attest, flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("alias", choices=CHECKPOINTS)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=24)
    a = p.parse_args()
    run(a.directory, a.alias, a.device, a.batch)
