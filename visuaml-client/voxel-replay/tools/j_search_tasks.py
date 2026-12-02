"""Task adapters for the budget-matched architecture search."""

import ast
from hashlib import sha256
from itertools import product

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from evaluate_developmental_architecture import Candidate, cohort, descriptors, optimize

ZOOLOGY_REVISION = "1ad20d193b6113cae1e8f3c655c300d7b4b3f4bb"
SCOPE_CONFIGS = list(product(("dense", "modular"), (False, True), (False, True)))
SEQUENCE_CONFIGS = list(product(("attention", "gru"), (24, 40), (False, True)))
VOCAB = 80
TRAIN_LENGTH, TEST_LENGTH, PAIRS = 24, 48, 4


def load_zoology(root):
    """Run the pinned upstream function body without installing its training stack."""
    path = root / "zoology/data/multiquery_ar.py"
    source = path.read_bytes()
    node = next(
        node for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef) and node.name == "multiquery_ar"
    )
    namespace = {"np": np, "torch": torch, "DataSegment": lambda x, y, **_: (x, y)}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[node.name], sha256(source).hexdigest()


def source_recall(seed, n):
    """Table retrieval with contiguous randomized queries, used only for source fitting."""
    rng = np.random.default_rng(seed)
    x = np.zeros((n, TRAIN_LENGTH), dtype=np.int64)
    y = np.full_like(x, -100)
    for inp, target in zip(x, y):
        keys = rng.choice(np.arange(1, VOCAB // 2), PAIRS, replace=False)
        values = rng.choice(np.arange(VOCAB // 2, VOCAB), PAIRS, replace=False)
        inp[:2 * PAIRS:2] = keys
        inp[1:2 * PAIRS:2] = values
        ordering = rng.permutation(PAIRS)
        inp[-PAIRS:] = keys[ordering]
        target[-PAIRS:] = values[ordering]
    return torch.from_numpy(x), torch.from_numpy(y)


def mqar(generator, seed, n, length):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        x, y = generator(VOCAB, n, length, seed, num_kv_pairs=PAIRS)
    # Reconstruct every answer from the original key/value prefix.
    keys, values = x[:, :2 * PAIRS:2], x[:, 1:2 * PAIRS:2]
    matches = x[:, :, None] == keys[:, None, :]
    mask = y != -100
    expected = (matches * values[:, None, :]).sum(-1)
    if not (torch.all(mask.sum(1) == PAIRS) and torch.equal(expected[mask], y[mask])):
        raise ValueError("upstream query alignment failed")
    return x, y


class RecallModel(nn.Module):
    def __init__(self, family, width, retrieval):
        super().__init__()
        self.embedding = nn.Embedding(VOCAB, width)
        self.role = nn.Embedding(3, width)
        self.family = family
        self.retrieval = retrieval
        if family == "gru":
            self.mixer = nn.GRU(width, width, batch_first=True)
        else:
            self.mixer = nn.MultiheadAttention(width, 4, batch_first=True)
        if retrieval:
            self.query = nn.Linear(width, width, bias=False)
            self.key = nn.Linear(width, width, bias=False)
        self.readout = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, VOCAB))

    def forward(self, x):
        t = torch.arange(x.size(1), device=x.device)
        prefix = 2 * PAIRS
        roles = torch.where(t < prefix, t % 2, 2)
        embed = self.embedding(x)
        hidden = embed + self.role(roles)
        if self.family == "gru":
            mixed, _ = self.mixer(hidden)
        else:
            mixed, _ = self.mixer(
                hidden, hidden, hidden, attn_mask=t[:, None] < t[None, :],
                need_weights=False,
            )
        hidden = hidden + mixed
        if self.retrieval:
            keys = self.key(embed[:, :prefix:2])
            values = embed[:, 1:prefix:2]
            weights = (self.query(embed) @ keys.transpose(-1, -2)) / keys.size(-1)**0.5
            retrieved = weights.softmax(-1) @ values
            hidden = hidden + retrieved * (t >= prefix)[None, :, None]
        return self.readout(hidden), hidden


class Task:
    def __init__(self, name, seed, generator=None, family="both"):
        self.name = name
        self.seed = seed
        if name == "scope":
            self.configs = list(range(len(SCOPE_CONFIGS)))
            self.train = cohort(seed, 2048, "train")
            self.dev = cohort(seed + 1, 192, "composition")
        else:
            self.configs = [
                i for i, config in enumerate(SEQUENCE_CONFIGS)
                if family == "both" or config[0] == family
            ]
            if name == "source":
                make = source_recall
            else:
                def make(seed, n):
                    return mqar(generator, seed, n, TRAIN_LENGTH)
            self.train = make(seed, 2048)
            self.dev = make(seed + 1, 192)

    def build(self, ix):
        torch.manual_seed(self.seed + 109)
        model = (Candidate(*SCOPE_CONFIGS[ix]) if self.name == "scope"
                 else RecallModel(*SEQUENCE_CONFIGS[ix]))
        return model, torch.optim.AdamW(model.parameters(), lr=0.003)

    def batch(self, model, optimizer, indices):
        if self.name == "scope":
            optimize(model, optimizer, self.train, [indices])
            return
        x, y = (tensor[indices] for tensor in self.train)
        optimizer.zero_grad(set_to_none=True)
        logits, _ = model(x)
        F.cross_entropy(logits.flatten(0, 1), y.flatten()).backward()
        optimizer.step()

    @torch.no_grad()
    def features(self, model, ix, level):
        if self.name == "scope":
            x, y, *_ = self.dev
            if level == "validation":
                logits = model(x)[0]
                return float(F.cross_entropy(logits, y))
            record = descriptors(model, self.train, self.dev, 0)
            return [record["conventional"], record["spectral"], record["geometry"]]
        x, y = self.dev
        logits, hidden = model(x)
        mask = y != -100
        loss = float(F.cross_entropy(logits[mask], y[mask]))
        if level == "validation":
            return loss
        config = SEQUENCE_CONFIGS[ix]
        basic = [
            loss, float((logits.argmax(-1)[mask] == y[mask]).float().mean()),
            sum(p.numel() for p in model.parameters()),
            float(config[0] == "attention"), float(config[2]),
        ]
        if level == "conventional":
            return [basic]
        h = hidden[mask]
        energy = torch.linalg.svdvals((h - h.mean(0)).double()).square()
        mass = energy / energy.sum().clamp_min(1e-12)
        spectral = basic + [float((-torch.xlogy(mass, mass).sum()).exp())]
        if level == "spectral":
            return [basic, spectral]
        targets = y[mask]
        keys = x[:, :2 * PAIRS:2]
        # Swap two stored values without changing the input token multiset.
        swap = x.clone()
        swap[:, 1], swap[:, 3] = x[:, 3], x[:, 1]
        touched = mask & ((x == keys[:, :1]) | (x == keys[:, 1:2]))
        after = model(swap)[0]
        delta = (logits.log_softmax(-1) - after.log_softmax(-1))[mask]
        effects = delta.gather(1, targets[:, None]).squeeze(1)
        geometry = spectral + [
            float(effects[touched[mask]].mean() - effects[~touched[mask]].mean())
        ]
        return [basic, spectral, geometry]


@torch.no_grad()
def score(name, model, dataset):
    x, y, *_ = dataset
    if name == "scope":
        pred = model(x)[0].argmax(-1)
        authorized = y < model.binding.out_features
        return {"primary": float((pred[authorized] == y[authorized]).float().mean())}
    correct_count = all_count = 0
    for a, b in zip(x.split(128), y.split(128)):
        pred = model(a)[0].argmax(-1)
        mask = b != -100
        correct = pred == b
        correct_count += int((correct & mask).sum())
        all_count += int((correct | ~mask).all(-1).sum())
    return {"primary": correct_count / int((y != -100).sum()),
            "all_queries": all_count / len(x)}


def held_out(name, seed, generator=None):
    if name == "scope":
        return cohort(seed + 900000, 1024, "long")
    if name == "source":
        return source_recall(seed + 900000, 512)
    return mqar(generator, seed + 900000, 512, TEST_LENGTH)
