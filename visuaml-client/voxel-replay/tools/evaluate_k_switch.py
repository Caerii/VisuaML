"""Test a bounded task-level motif probe under J-phase wall-time caps."""

from argparse import ArgumentParser
import ast
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
import torch

from evaluate_j_search import digest, evaluate, search, summarize, write
from j_search_tasks import (
    PAIRS,
    SEQUENCE_CONFIGS,
    TEST_LENGTH,
    TRAIN_LENGTH,
    VOCAB,
    ZOOLOGY_REVISION,
    RecallModel,
    Task,
    load_zoology,
    mqar,
)

DOMAINS = ("standard", "latest_write", "first_write")
POLICIES = (
    "static",
    "halving",
    "pair_halving",
    "always_latest",
    "extended_table",
    "motif",
)
LATEST = len(SEQUENCE_CONFIGS)
EXTENDED = LATEST + 1
PANEL = 64
# 5% one-sided Hoeffding bound for one bounded paired statistic.
ALPHA = 0.05
PRACTICAL_MARGIN = 0.05


def load_updates(root):
    path = root / "zoology/data/forgetting_mqar.py"
    source = path.read_bytes()
    node = next(
        n
        for n in ast.parse(source).body
        if isinstance(n, ast.FunctionDef) and n.name == "forgetting_mqar"
    )
    namespace = {"np": np, "torch": torch, "DataSegment": lambda x, y, **_: (x, y)}
    exec(
        compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace
    )
    return namespace[node.name], sha256(source).hexdigest()


def conceptual_answers(x, y, slots):
    """Compute both read semantics without using the labels as answers."""
    keys = x[:, : 2 * slots : 2]
    values = x[:, 1 : 2 * slots : 2]
    match = x[:, :, None] == keys[:, None, :]
    mask = y != -100
    if not match.any(-1)[mask].all():
        raise ValueError("scored query has no stored key")
    first = match.long().argmax(-1)
    last = slots - 1 - match.flip(-1).long().argmax(-1)
    return values.gather(1, first), values.gather(1, last)


def examples(domain, generator, updates, seed, n, length):
    slots = PAIRS if domain == "standard" else PAIRS + 2
    if domain == "standard":
        return mqar(generator, seed, n, length), slots
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        x, y = updates(VOCAB, n, length, seed, num_kv_pairs=PAIRS, num_updates=2)
    first, last = conceptual_answers(x, y, slots)
    mask = y != -100
    if not (torch.all(mask.sum(1) == PAIRS) and torch.equal(y[mask], last[mask])):
        raise ValueError("upstream overwrite labels differ from latest-write semantics")
    if domain == "first_write":
        y = torch.where(mask, first, y)
    return (x, y), slots


def read_probe(data, slots):
    """Estimate where replacing the first-write read by the latest write helps."""
    x, y = (v[:PANEL] for v in data)
    first, last = conceptual_answers(x, y, slots)
    mask = y != -100
    corrected = (last == y) & mask & (first != y)
    damaged = (first == y) & mask & (last != y)
    gains = (corrected.sum(-1) - damaged.sum(-1)) / mask.sum(-1)
    estimate = float(gains.mean())
    lower = estimate - (2 * np.log(1 / ALPHA) / len(x)) ** 0.5
    return {
        "queries": int(mask.sum()),
        "conflicting_queries": int(((first != last) & mask).sum()),
        "predicted_gain": estimate,
        "gain_lower_bound": float(lower),
        "switch": bool(lower > PRACTICAL_MARGIN),
    }


class LatestRead(RecallModel):
    """Same learned model with a slot mask that suppresses overwritten writes."""

    def __init__(self, default, slots, suppress_superseded=True):
        super().__init__(*SEQUENCE_CONFIGS[default])
        if not self.retrieval or self.family != "attention":
            raise ValueError(
                "experiment requires the frozen retrieval-attention default"
            )
        self.slots = slots
        self.suppress_superseded = suppress_superseded

    def forward(self, x):
        t = torch.arange(x.size(1), device=x.device)
        prefix = 2 * self.slots
        roles = torch.where(t < prefix, t % 2, 2)
        embed = self.embedding(x)
        hidden = embed + self.role(roles)
        mixed, _ = self.mixer(
            hidden,
            hidden,
            hidden,
            attn_mask=t[:, None] < t[None, :],
            need_weights=False,
        )
        key_ids = x[:, :prefix:2]
        key = self.key(embed[:, :prefix:2])
        val = embed[:, 1:prefix:2]
        weights = (self.query(embed) @ key.transpose(-1, -2)) / key.size(-1) ** 0.5
        if self.suppress_superseded:
            index = torch.arange(self.slots, device=x.device)
            superseded = (
                (key_ids[:, :, None] == key_ids[:, None, :])
                & (index[:, None] < index[None, :])
            ).any(-1)
            weights = weights.masked_fill(superseded[:, None, :], -torch.inf)
        retrieved = weights.softmax(-1) @ val
        hidden = hidden + mixed + retrieved * (t >= prefix)[None, :, None]
        return self.readout(hidden), hidden


class SwitchTask(Task):
    name = "mqar"

    def __init__(self, domain, seed, generator, updates, default):
        self.seed, self.default = seed, default
        self.train, self.slots = examples(
            domain, generator, updates, seed, 768, TRAIN_LENGTH
        )
        self.dev, _ = examples(
            domain, generator, updates, seed + 1, PANEL, TRAIN_LENGTH
        )
        self.configs = list(range(EXTENDED + 1))

    def build(self, ix):
        if ix < LATEST:
            return super().build(ix)
        torch.manual_seed(self.seed + 109)
        model = LatestRead(self.default, self.slots, suppress_superseded=ix == LATEST)
        return model, torch.optim.AdamW(model.parameters(), lr=0.003)


def run_policy(directory, task, policy, default, cap, started):
    probe = None
    if policy == "motif":
        probe_start = perf_counter()
        probe = read_probe(task.dev, task.slots)
        probe["seconds"] = perf_counter() - probe_start
        selected = LATEST if probe["switch"] else default
        actual_policy = "static"
    elif policy in ("always_latest", "extended_table"):
        selected = LATEST if policy == "always_latest" else EXTENDED
        actual_policy = "static"
    else:
        selected = default
        actual_policy = "halving" if policy == "pair_halving" else policy
        if policy == "pair_halving":
            task.configs = [default, LATEST]
    result = search(directory, task, actual_policy, {"static": selected}, cap, started)
    return {**result, "policy": policy, "probe": probe}


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("freeze", "search", "score"))
    for name in ("directory", "upstream", "prior"):
        p.add_argument(name, type=Path)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    root = args.directory
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / "frozen.json"
    generator, upstream_hash = load_zoology(args.upstream)
    updates, update_hash = load_updates(args.upstream)
    head = subprocess.check_output(
        ["git", "-C", str(args.upstream), "rev-parse", "HEAD"], text=True
    ).strip()
    if head != ZOOLOGY_REVISION:
        raise ValueError("unexpected upstream revision")
    code = {
        f.name: digest(f)
        for f in (
            Path(__file__),
            Path(__file__).with_name("evaluate_j_search.py"),
            Path(__file__).with_name("j_search_tasks.py"),
        )
    }
    inputs = {
        "code": code,
        "upstream": head,
        "mqar_sha": upstream_hash,
        "updates_sha": update_hash,
        "prior_sha": digest(args.prior),
    }
    if args.action == "freeze":
        if manifest.exists():
            raise FileExistsError(manifest)
        prior = json.loads(args.prior.read_text(encoding="utf8"))
        w = prior["configs"]["mqar"]
        if prior["upstream_sha256"] != upstream_hash:
            raise ValueError("upstream generator drifted from J phase")
        write(
            manifest,
            {
                **inputs,
                "cap": w["cap"],
                "static": w["static"],
                "domains": DOMAINS,
                "policies": POLICIES,
                "alpha": ALPHA,
                "practical_margin": PRACTICAL_MARGIN,
                "panel": PANEL,
                "seeds": [
                    (930013 if args.smoke else 972017) + i * 127
                    for i in range(2 if args.smoke else 20)
                ],
            },
        )
        return
    frozen = json.loads(manifest.read_text(encoding="utf8"))
    if any(frozen[k] != v for k, v in inputs.items()):
        raise ValueError("frozen inputs drifted")
    cap, default = frozen["cap"], frozen["static"]
    summaries = {}
    for domain in frozen["domains"]:
        rows = []
        for seed in frozen["seeds"]:
            if args.action == "score":
                target, _ = examples(
                    domain, generator, updates, seed + 900000, 512, TEST_LENGTH
                )
            for policy in np.random.default_rng([seed, 448]).permutation(
                frozen["policies"]
            ):
                directory = root / domain / str(seed) / policy
                receipt = directory / "search.json"
                if args.action == "search":
                    if receipt.exists():
                        continue
                    started = perf_counter()
                    directory.mkdir(parents=True, exist_ok=True)
                    marker = directory / "started.json"
                    if marker.exists():
                        row = {
                            "seed": seed,
                            "policy": policy,
                            "cap": cap,
                            "checkpoint": None,
                            "wall_seconds": cap,
                            "probe": None,
                            "interrupted": True,
                        }
                    else:
                        write(marker, {"cap": cap})
                        task = SwitchTask(domain, seed, generator, updates, default)
                        row = run_policy(directory, task, policy, default, cap, started)
                    write(receipt, {**row, "manifest": digest(manifest)})
                else:
                    row = json.loads(receipt.read_text(encoding="utf8"))
                    if row["manifest"] != digest(manifest):
                        raise ValueError("search receipt refers to another protocol")
                    task = SwitchTask(domain, seed, generator, updates, default)
                    row["score"] = evaluate(directory, row, task, target)
                    rows.append(row)
            print(domain, seed, args.action, flush=True)
        if args.action == "score":
            summaries[domain] = {
                "summary": summarize(rows, frozen["policies"]),
                "rows": rows,
            }
            write(
                root / f"{domain}.json",
                {"manifest": digest(manifest), **summaries[domain]},
            )
    if args.action == "score":
        write(
            root / "results.json", {"manifest": digest(manifest), "domains": summaries}
        )


if __name__ == "__main__":
    main()
