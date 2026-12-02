"""Compare identical predictions across RT assignments on a common trial panel."""

from argparse import ArgumentParser
from hashlib import sha1
from itertools import combinations
from pathlib import Path

from netCDF4 import Dataset
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from huggingface_hub import hf_hub_download

from .common import CHECKPOINTS, PACKAGED_SHA1, WINDOW, digest, read, save, snapshot
from .geometry_confirmation import DISTIL
from .predict import batches

OFFSETS = tuple(range(-3, 4))
MODELS = ("gpt2", "qwen", "distilgpt2")


@torch.inference_mode()
def distil(rows, device):
    repo, rev = DISTIL
    weights = Path(
        hf_hub_download(repo, "model.safetensors", revision=rev, local_files_only=True)
    )
    tok = AutoTokenizer.from_pretrained(weights.parent, local_files_only=True)
    baseline = AutoTokenizer.from_pretrained(snapshot("gpt2"), local_files_only=True)
    if tok.get_vocab() != baseline.get_vocab():
        raise ValueError("DistilGPT-2 and GPT-2 ID mappings differ")
    model = (
        AutoModelForCausalLM.from_pretrained(
            weights.parent,
            local_files_only=True,
            dtype=torch.float32,
            attn_implementation="sdpa",
        )
        .eval()
        .to(device)
    )
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    out = {}
    for n, group in batches(enumerate(rows), "gpt2", 48):
        ids = torch.tensor(
            [r["models"]["gpt2"]["clean"] for _, r in group], device=device
        )
        states = model.base_model(input_ids=ids, use_cache=False).last_hidden_state
        lp = model.lm_head(states[:, WINDOW - 1 : WINDOW - 1 + n]).log_softmax(-1)
        observed = -lp.gather(-1, ids[:, WINDOW:, None]).squeeze(-1).sum(1) / np.log(2)
        out.update(zip((r["id"] for _, r in group), observed.tolist(), strict=True))
    return out, {"revision": rev, "weights_sha256": digest(weights)}


def panel(root, run):
    assembly = root / "futrell-packaged.nc"
    if sha1(assembly.read_bytes()).hexdigest() != PACKAGED_SHA1:
        raise ValueError("Wrong package")
    with Dataset(assembly) as d:
        rt = d["data"][:].filled(np.nan)
        i, j = np.where((rt > 100) & (rt < 3000))
        table = pd.DataFrame(
            {
                "story": d["story_id"][:][i],
                "zone": d["word_id"][:][i],
                "reader": d["subject_id"][:][j],
                "packaged": rt[i, j],
            }
        )
    corrected = pd.read_csv(
        root / "naturalstories/naturalstories_RTS/processed_RTs.tsv",
        sep="\t",
        usecols=["item", "zone", "WorkerId", "RT"],
    ).rename(columns={"item": "story", "WorkerId": "reader"})
    for k in OFFSETS:
        table = table.merge(
            corrected.assign(zone=corrected.zone - k).rename(columns={"RT": str(k)}),
            on=["story", "zone", "reader"],
            validate="one_to_one",
        )
    rows = read(run / "manifest.json.gz")["rows"]
    words = pd.DataFrame(
        [{"story": r["story"], "zone": r["zone"], "id": r["id"]} for r in rows]
    )
    return table.merge(words, on=["story", "zone"], validate="many_to_one"), rows


def corr(x, y):
    a = x - x.mean(axis=0)
    b = y - y.mean(axis=0)
    return a.T @ b / np.sqrt((a * a).sum(0)[:, None] * (b * b).sum(0)[None, :])


def evaluate(table, predictions):
    keys = ("packaged", *map(str, OFFSETS))
    ids, words = pd.factorize(table.id, sort=True)
    readers, reader_ids = pd.factorize(table.reader, sort=True)
    y = table[list(keys)].to_numpy()
    # The panel has one trial per intersecting reader and word.
    matrix = np.zeros((len(words), len(reader_ids), len(keys) + 1))
    matrix[ids, readers, :-1] = y
    matrix[ids, readers, -1] = 1
    x = np.array([[predictions[a][k] for a in MODELS] for k in words])
    stories = np.array([int(k.split(":")[1]) for k in words])
    rng = np.random.default_rng(620497)
    split = []
    for _ in range(10):
        ix = rng.permutation(len(reader_ids))
        left, right = np.array_split(ix, 2)
        a, b = matrix[:, left].sum(1), matrix[:, right].sum(1)
        use = (a[:, -1] > 0) & (b[:, -1] > 0)
        r = np.diag(corr(a[use, :-1] / a[use, -1:], b[use, :-1] / b[use, -1:]))
        split.append(2 * r / (1 + r))
    ceiling = np.median(split, axis=0)
    means = matrix.sum(1)
    point = corr(x, means[:, :-1] / means[:, -1:])
    draws = []
    groups = {k: np.flatnonzero(stories == k) for k in sorted(set(stories))}
    # Flatten once so each bootstrap is one matrix-vector contraction.
    packed = matrix.transpose(0, 2, 1).copy().reshape(-1, len(reader_ids))
    for _ in range(800):
        draw = rng.multinomial(
            len(reader_ids), np.full(len(reader_ids), 1 / len(reader_ids))
        )
        ix = np.concatenate([groups[k] for k in rng.choice(list(groups), len(groups))])
        boot = (packed @ draw).reshape(len(words), -1)[ix]
        use = boot[:, -1] > 0
        draws.append(corr(x[ix][use], boot[use, :-1] / boot[use, -1:]))
    draws = np.array(draws)

    def ci(a):
        return np.quantile(a, [0.025, 0.975], axis=0).tolist()

    return {
        "trials": len(table),
        "words": len(words),
        "readers": len(reader_ids),
        "stories": len(groups),
        "offsets": keys,
        "models": MODELS,
        "raw": point.tolist(),
        "ceiling": ceiling.tolist(),
        "normalized": (point / ceiling).tolist(),
        "joint_raw_ci95": ci(draws),
        "corrected_minus_packaged_ci95": ci(draws[:, :, 4] - draws[:, :, 0]),
        "order": {
            k: [MODELS[i] for i in np.argsort(-point[:, j])] for j, k in enumerate(keys)
        },
        "pairwise_raw_differences_ci95": {
            f"{MODELS[i]}-{MODELS[j]}": ci(draws[:, i] - draws[:, j])
            for i, j in combinations(range(len(MODELS)), 2)
        },
    }


def run(root, out, device):
    source = root / "confirmation"
    table, rows = panel(root, source)
    manifest = digest(source / "manifest.json.gz")
    predictions = {}
    checkpoints = {}
    for alias in CHECKPOINTS:
        path = source / f"native-{alias}.json.gz"
        r = read(path)
        assert r["manifest_sha256"] == manifest
        predictions[alias] = {p["id"]: p["arms"]["clean"]["bits"] for p in r["rows"]}
        checkpoints[alias] = {
            "checkpoint": r["checkpoint"],
            "native_sha256": digest(path),
        }
    predictions["distilgpt2"], checkpoints["distilgpt2"] = distil(rows, device)
    torch.set_num_threads(1)
    score = evaluate(table, predictions)
    save(
        out,
        {
            "package_sha1": PACKAGED_SHA1,
            "manifest_sha256": manifest,
            "checkpoints": checkpoints,
            **score,
        },
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    run(a.root, a.output, a.device)
