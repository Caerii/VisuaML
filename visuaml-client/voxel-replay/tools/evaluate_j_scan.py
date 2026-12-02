"""Run task transfer on SCAN's official length split with independent source fitting."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter
import json
import subprocess

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from evaluate_j_search import digest, fitted, search, summarize, train_step, write
from j_search_tasks import SEQUENCE_CONFIGS

REVISION = "c4b756cbc010d75c912f16c42c8f15dc6b7e6c8f"
IN = (
    "walk",
    "run",
    "jump",
    "look",
    "turn",
    "left",
    "right",
    "opposite",
    "around",
    "twice",
    "thrice",
    "and",
    "after",
)
OUT = ("I_WALK", "I_RUN", "I_JUMP", "I_LOOK", "I_TURN_LEFT", "I_TURN_RIGHT")
INPUT_WIDTH, OUTPUT_WIDTH = 12, 49


def encode(rows):
    x = torch.zeros((len(rows), INPUT_WIDTH), dtype=torch.long)
    y = torch.full((len(rows), OUTPUT_WIDTH), -100, dtype=torch.long)
    for i, (inputs, outputs) in enumerate(rows):
        if len(inputs) > INPUT_WIDTH or len(outputs) >= OUTPUT_WIDTH:
            raise ValueError("sequence exceeds protocol representation")
        x[i, : len(inputs)] = torch.tensor([IN.index(t) + 1 for t in inputs])
        y[i, : len(outputs) + 1] = torch.tensor(
            [OUT.index(t) + 1 for t in outputs] + [0]
        )
    return x, y


def official(file):
    pairs = []
    for line in file.read_text(encoding="utf8").splitlines():
        a, b = line.removeprefix("IN: ").split(" OUT: ")
        pairs.append((a.split(), b.split()))
    return encode(pairs)


def commands(seed, n, max_actions):
    """Independently generated repeat-and-concatenate source tasks."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        cmd, output = [], []
        count = int(rng.integers(1, 4))
        for i in range(count):
            if i:
                cmd.append("and")
            verb, turn, repeat = (
                int(rng.integers(4)),
                int(rng.integers(2)),
                int(rng.integers(1, 4)),
            )
            cmd.append(IN[verb])
            seq = [OUT[verb]]
            if rng.random() < 0.7:
                cmd.append(("left", "right")[turn])
                seq.insert(0, OUT[4 + turn])
            if repeat > 1:
                cmd.append(("twice", "thrice")[repeat - 2])
            output.extend(seq * repeat)
        if len(output) <= max_actions:
            rows.append((cmd, output))
    return encode(rows)


class Transducer(nn.Module):
    def __init__(self, family, width, retrieval):
        super().__init__()
        self.family, self.retrieval = family, retrieval
        self.encoder_embedding = nn.Embedding(len(IN) + 1, width)
        self.encoder_pos = nn.Parameter(torch.randn(INPUT_WIDTH, width) * 0.03)
        self.decoder_pos = nn.Parameter(torch.randn(OUTPUT_WIDTH, width) * 0.03)
        self.encoder = (
            nn.GRU(width, width, batch_first=True)
            if family == "gru"
            else nn.MultiheadAttention(width, 4, batch_first=True)
        )
        self.mixer = nn.Sequential(nn.Linear(width, width), nn.Tanh())
        if retrieval:
            self.attend = nn.MultiheadAttention(width, 4, batch_first=True)
        self.output = nn.Linear(width, len(OUT) + 1)

    def forward(self, x, length):
        h = self.encoder_embedding(x) + self.encoder_pos
        valid = x != 0
        if self.family == "gru":
            h = self.encoder(h)[0]
        else:
            h = (
                h
                + self.encoder(h, h, h, key_padding_mask=~valid, need_weights=False)[0]
            )
        pooled = (h * valid[..., None]).sum(1) / valid.sum(1, keepdim=True)
        steps = torch.arange(length, device=x.device).clamp(
            max=len(self.decoder_pos) - 1
        )
        at = self.decoder_pos[steps][None, :, :] + pooled[:, None, :]
        if self.retrieval:
            at = (
                at
                + self.attend(at, h, h, key_padding_mask=~valid, need_weights=False)[0]
            )
        port = self.mixer(at)
        return self.output(port), port


class ScanTask:
    name = "scan"
    configs = list(range(len(SEQUENCE_CONFIGS)))

    def __init__(self, seed, train, dev):
        self.seed, self.train, self.dev = seed, train, dev

    def build(self, ix):
        torch.manual_seed(self.seed + 109)
        model = Transducer(*SEQUENCE_CONFIGS[ix])
        return model, torch.optim.AdamW(model.parameters(), lr=0.003)

    def batch(self, model, optimizer, indices):
        x, y = (tensor[indices] for tensor in self.train)
        used = int((y >= 0).sum(1).max())
        y = y[:, :used]
        logits = model(x, used)[0]
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    @torch.no_grad()
    def features(self, model, ix, level):
        x, y = self.dev
        used = int((y >= 0).sum(1).max())
        y = y[:, :used]
        logits, port = model(x, used)
        mask = y >= 0
        loss = float(F.cross_entropy(logits[mask], y[mask]))
        if level == "validation":
            return loss
        config = SEQUENCE_CONFIGS[ix]
        conventional = [
            loss,
            float((logits.argmax(-1)[mask] == y[mask]).float().mean()),
            sum(p.numel() for p in model.parameters()),
            float(config[0] == "attention"),
            float(config[2]),
        ]
        h = port[mask]
        power = torch.linalg.svdvals((h - h.mean(0)).double()).square()
        mass = power / power.sum().clamp_min(1e-12)
        spectral = conventional + [float((-torch.xlogy(mass, mass).sum()).exp())]
        edit = x.clone()
        edit[:, 0] = edit[:, 0] % 4 + 1
        patched = model(edit, used)[0]
        lp_delta = (logits.log_softmax(-1) - patched.log_softmax(-1))[mask]
        probe = float(lp_delta.gather(1, y[mask][:, None]).mean())
        return [conventional, spectral, spectral + [probe]]


@torch.no_grad()
def exact(model, data):
    total = 0
    for x, y in zip(data[0].split(128), data[1].split(128), strict=True):
        out = model(x, y.size(1))[0].argmax(-1)
        total += int(((out == y) | (y < 0)).all(1).sum())
    return total / len(data[0])


def freeze(root, train_file, test_file):
    rows, times = [], []
    start = perf_counter()
    for seed in (30031, 30047, 30059):
        task = ScanTask(seed, commands(seed, 1400, 7), commands(seed + 1, 190, 7))
        harder = commands(seed + 2, 130, 11)
        for ix in task.configs:
            state = {ix: [*task.build(ix), 0]}
            tic = perf_counter()
            curve = []
            for step in range(100):
                train_step(task, state, ix)
                if step in (3, 7, 11):
                    curve.append(task.features(state[ix][0], ix, "validation"))
                if step == 11:
                    features = task.features(state[ix][0], ix, "geometry")
            times.append([ix, perf_counter() - tic])
            rows.append(
                {
                    "candidate": ix,
                    "features": [curve] + features,
                    "target": exact(state[ix][0], harder),
                }
            )
    winner = max(
        range(len(SEQUENCE_CONFIGS)),
        key=lambda i: np.mean([r["target"] for r in rows if r["candidate"] == i]),
    )
    cap = float(1.5 * np.median([t for i, t in times if i == winner]))
    write(root / "source.json", {"rows": rows, "timings": times})
    write(
        root / "frozen.json",
        {
            "cap": cap,
            "static": winner,
            "prior": [i for i, c in enumerate(SEQUENCE_CONFIGS) if c[2]],
            "fits": [fitted(rows, i) for i in range(4)],
            "archive_seconds": perf_counter() - start,
            "source_sha256": digest(root / "source.json"),
            "train_sha256": digest(train_file),
            "test_git_blob": subprocess.check_output(
                [
                    "git",
                    "-C",
                    str(test_file.parents[1]),
                    "rev-parse",
                    "HEAD:length_split/tasks_test_length.txt",
                ],
                text=True,
            ).strip(),
            "code": {
                file.name: digest(file)
                for file in (
                    Path(__file__),
                    Path(__file__).with_name("evaluate_j_search.py"),
                    Path(__file__).with_name("j_search_tasks.py"),
                )
            },
            "seeds": [84037 + i * 127 for i in range(6)],
        },
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "search", "score"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("upstream", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    root = args.directory
    root.mkdir(parents=True, exist_ok=True)
    revision = subprocess.check_output(
        ["git", "-C", str(args.upstream), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != REVISION:
        raise ValueError("wrong SCAN revision")
    train_file = args.upstream / "length_split/tasks_train_length.txt"
    test_file = args.upstream / "length_split/tasks_test_length.txt"
    manifest = root / "frozen.json"
    if args.action == "freeze":
        if manifest.exists():
            raise FileExistsError(manifest)
        freeze(root, train_file, test_file)
        return
    protocol = json.loads(manifest.read_text(encoding="utf8"))
    if any(
        digest(Path(__file__).with_name(name)) != checksum
        for name, checksum in protocol["code"].items()
    ):
        raise ValueError("frozen SCAN code drift")
    if protocol["train_sha256"] != digest(train_file):
        raise ValueError("frozen SCAN training data drift")
    training = official(train_file)
    rows = []
    policies = ("static", "motif", "halving")
    for seed in protocol["seeds"]:
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(training[0]))
        train, dev = [
            tuple(a[ix] for a in training) for ix in (order[192:], order[:192])
        ]
        for policy in rng.permutation(policies):
            started = perf_counter()
            directory = root / str(seed) / policy
            directory.mkdir(parents=True, exist_ok=True)
            receipt = directory / "search.json"
            task = ScanTask(seed, train, dev)
            if args.action == "search":
                if receipt.exists():
                    continue
                row = search(
                    directory, task, policy, protocol, protocol["cap"], started
                )
                write(receipt, {**row, "manifest": digest(manifest)})
            else:
                row = json.loads(receipt.read_text(encoding="utf8"))
                if row["manifest"] != digest(manifest):
                    raise ValueError("frozen plan mismatch")
                saved = row["checkpoint"]
                accuracy = 0.0
                if saved:
                    path = directory / saved["path"]
                    if digest(path) != saved["sha256"]:
                        raise ValueError("bad checkpoint")
                    model = task.build(saved["candidate"])[0]
                    model.load_state_dict(torch.load(path, weights_only=True))
                    target = official(test_file)
                    checksum = subprocess.check_output(
                        ["git", "hash-object", str(test_file)], text=True
                    ).strip()
                    if checksum != protocol["test_git_blob"]:
                        raise ValueError("frozen SCAN test data drift")
                    accuracy = exact(model, target)
                rows.append({**row, "score": {"primary": accuracy}})
        print(seed, args.action, flush=True)
    if args.action == "score":
        write(
            root / "results.json", {"rows": rows, "summary": summarize(rows, policies)}
        )


if __name__ == "__main__":
    main()
