"""Recover authenticated shared neural state across the cache/authority boundary."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from threading import Barrier, Lock
from time import perf_counter, sleep

import numpy as np
import torch

from evaluate_adaptive_repair import open_db, write as write_cache
from evaluate_j_repair import SharedTable
from evaluate_j_search import write
from evaluate_scope_development import DEPTH, Control, examples


class Store:
    """Trusted append-only inputs and roots are held outside the replaceable cache."""

    def __init__(self, root, checkpoint):
        self.root, self.checkpoint = root, checkpoint
        self.cache = root / "cache.sqlite"
        self.log = root / "authority.sqlite"
        self.lock = Lock()
        self.resident = None
        self.identity = sha256(checkpoint.read_bytes()).hexdigest()
        self.model = Control("scope_supervised").eval()
        with np.load(checkpoint, allow_pickle=False) as data:
            self.model.load_state_dict(
                {k: torch.from_numpy(data[k]) for k in data.files}
            )
        self.rows = examples(np.random.default_rng(78109), 48, "composition")[0]
        with closing(sqlite3.connect(self.log)) as db, db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=FULL")
            db.execute("""CREATE TABLE IF NOT EXISTS epochs(
                epoch INTEGER PRIMARY KEY, parent TEXT, row INTEGER, value INTEGER,
                n INTEGER NOT NULL, root TEXT)""")
            db.execute("INSERT OR IGNORE INTO epochs VALUES(0,NULL,NULL,NULL,48,NULL)")

    def history(self):
        with closing(sqlite3.connect(self.log)) as db:
            return list(
                db.execute(
                    "SELECT epoch,parent,row,value,n,root FROM epochs ORDER BY epoch"
                )
            )

    def reconstruct(self, history, mode="multi"):
        length = history[-1][4]
        net = SharedTable(self.model, self.rows[:length], self.identity, mode)
        for _, _, index, value, _, _ in history:
            if index is not None and index < 2 + 4 * length:
                net.transition(index, value)
        return net

    def install(self, net, changed=None):
        with closing(open_db(self.cache)) as db:
            nodes, hashes = changed or (range(len(net.graph)), range(1, len(net.tree)))
            write_cache(db, net, nodes, hashes)

    def publish(self, ticket, net):
        root = net.tree[1].hex()
        with closing(sqlite3.connect(self.log)) as db, db:
            updated = db.execute(
                "UPDATE epochs SET root=? WHERE epoch=? AND root IS NULL",
                (root, ticket),
            ).rowcount
            if updated != 1:
                raise ValueError("publication must finalize a unique pending epoch")
        return root

    @torch.no_grad()
    def recover(self):
        history = self.history()
        net = self.reconstruct(history)
        root = net.tree[1].hex()
        if history[-1][-1] is not None and root != history[-1][-1]:
            raise ValueError("authoritative replay root disagrees with committed root")
        self.install(net)
        if history[-1][-1] is None:
            self.publish(history[-1][0], net)
        self.resident = net
        return net

    @torch.no_grad()
    def append(self, index, value, *, resize=None, crash=None):
        with self.lock:
            history = self.history()
            old = history[-1]
            if old[-1] is None:
                raise ValueError("recover the prior pending transaction first")
            ticket = old[0] + 1
            with closing(sqlite3.connect(self.log)) as db, db:
                db.execute("BEGIN IMMEDIATE")
                if db.execute("SELECT MAX(epoch) FROM epochs").fetchone()[0] != old[0]:
                    raise ValueError("authority advanced; retry from new base")
                db.execute(
                    "INSERT INTO epochs VALUES(?,?,?,?,?,NULL)",
                    (ticket, old[-1], index, value, resize or old[4]),
                )
            if crash == "intent":
                raise InterruptedError("after durable intent")
            target = self.history()
            if resize:
                net = self.reconstruct(target)
                changed = None
            else:
                net = self.resident
                if net is None or net.tree[1].hex() != old[-1]:
                    net = self.reconstruct(history)
                changed = net.transition(index, value)
            self.install(net, changed)
            if crash == "cache":
                raise InterruptedError("after cache commit before root publication")
            root = self.publish(ticket, net)
            self.resident = net
            return ticket, root

    def read(self):
        # Each SQLite snapshot is coherent. If the cache is ahead of the latest
        # issued root, or the authority advances while it is being read, retry.
        with closing(sqlite3.connect(self.cache)) as db:
            db.execute("BEGIN")
            header = db.execute("SELECT topology,root FROM header WHERE i=0").fetchone()
            # Inspect one actual read footprint from the same SQLite snapshot.
            leaves = dict(db.execute("SELECT i,digest FROM tree"))
            cached = dict(
                (i, (bias, value))
                for i, bias, value in db.execute(
                    "SELECT i,bias,value FROM nodes WHERE i IN (1,5)"
                )
            )
            check = self.history()[-1]
        if check[-1] is None or header[1] != check[-1]:
            return None
        # Reconstruct metadata without recomputing the neural graph on the read path.
        n = 1 << (2 + 4 * check[4] - 1).bit_length()
        for i, parents in ((1, [0]), (5, [2, 4])):
            bias, value = cached[i]
            h = sha256()
            metadata = json.dumps([i, parents, bias]).encode()
            for item in (metadata, bytes.fromhex(self.identity), value):
                h.update(item)
            node = n + i
            expected = h.digest()
            while node > 1:
                sibling = leaves[node ^ 1]
                expected = sha256(
                    (sibling + expected) if node % 2 else (expected + sibling)
                ).digest()
                node //= 2
            if expected.hex() != check[-1]:
                raise ValueError("cached read footprint proof failed")
        return check[0], header[1]


@torch.no_grad()
def benchmark(store):
    inputs = [int(v) for v in store.rows[0, DEPTH:-1]]
    updates = [
        (0, i % 7 + 1) if i % 4 == 0 else (3 + 4 * (i % 48), inputs[i % 8])
        for i in range(48)
    ]
    modes = {}
    final = None
    for mode in ("rebuild", "multi", "scan", "native"):
        t = perf_counter()
        net = SharedTable(
            store.model,
            store.rows,
            store.identity,
            "scan" if mode == "native" else mode,
        )
        init = perf_counter() - t
        elapsed = []
        for index, value in updates:
            t = perf_counter()
            if mode == "native":
                net.bias[index] = value
                output = net.native()
            else:
                net.transition(index, value)
                output = np.concatenate([net.values[i] for i in net.outputs], axis=0)
            elapsed.append(perf_counter() - t)
        if final is None:
            final = output
        else:
            np.testing.assert_allclose(output, final, atol=8e-6, rtol=0)
        modes[mode] = {
            "initialization_seconds": init,
            "update_seconds": sum(elapsed),
            "p95_update_seconds": float(np.quantile(elapsed, 0.95)),
        }
    return modes


def run(root, checkpoint):
    if any(root.iterdir()):
        raise ValueError("choose a new runtime work directory")
    store = Store(root, checkpoint)
    start = perf_counter()
    store.recover()
    modes = benchmark(store)
    first = store.read()
    if first is None:
        raise ValueError("initial state did not publish")
    backup = root / "old.sqlite"
    with (
        closing(sqlite3.connect(store.cache)) as src,
        closing(sqlite3.connect(backup)) as dst,
    ):
        src.backup(dst)
    barrier = Barrier(4)

    def writer(offset):
        barrier.wait()
        return [
            store.append(
                0 if i == 2 else 3 + 4 * (offset + i),
                i + 1 if i == 2 else int(store.rows[0, DEPTH + i]),
            )[0]
            for i in range(6)
        ]

    def reader():
        barrier.wait()
        snapshots = []
        for _ in range(70):
            snapshots.append(store.read())
            sleep(0.003)
        return snapshots

    concurrent_start = perf_counter()
    with ThreadPoolExecutor(max_workers=4) as pool:
        writers = [pool.submit(writer, i * 6) for i in range(2)]
        readers = [pool.submit(reader) for _ in range(2)]
        written = sorted(epoch for worker in writers for epoch in worker.result())
        observed = [worker.result() for worker in readers]
    if written != list(range(1, 13)):
        raise ValueError("serialized writers lost or duplicated an update")
    auth = dict((epoch, root) for epoch, _, _, _, _, root in store.history())
    for reader_rows in observed:
        snapshots = [r for r in reader_rows if r is not None]
        if not snapshots:
            raise ValueError("reader captured no committed state")
        if any(auth[epoch] != root for epoch, root in snapshots):
            raise ValueError("reader observed an unauthoritative snapshot")
        if [p[0] for p in snapshots] != sorted(p[0] for p in snapshots):
            raise ValueError("reader observed a rollback")
    concurrent_seconds = perf_counter() - concurrent_start

    recovery = {}
    for fault in ("intent", "cache"):
        child = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                str(root),
                str(checkpoint),
                "--interrupt",
                fault,
            ],
            check=False,
        )
        if child.returncode != 18 or store.history()[-1][-1] is not None:
            raise ValueError("interruption window was missed")
        t = perf_counter()
        store.recover()
        if store.read() is None:
            raise ValueError("recovery failed to publish a certified snapshot")
        recovery[fault] = perf_counter() - t
    old_topology = store.read()
    store.append(None, None, resize=36)
    if store.read() is None or store.read() == old_topology:
        raise ValueError("migration did not publish a new snapshot")
    with closing(sqlite3.connect(store.cache)) as db, db:
        db.execute("UPDATE nodes SET value=? WHERE i=5", (b"damaged",))
    try:
        store.read()
    except ValueError:
        corrupt_rejected = True
    else:
        raise ValueError("corrupted read footprint passed")
    with (
        closing(sqlite3.connect(backup)) as src,
        closing(sqlite3.connect(store.cache)) as dst,
    ):
        src.backup(dst)
    if store.read() is not None:
        raise ValueError("stale cache passed authority check")
    store.recover()
    if store.read() is None:
        raise ValueError("cannot reopen after rolling cache back")
    return {
        "writer_epochs": written,
        "reader_attempts": sum(map(len, observed)),
        "verified_snapshots": sum(x is not None for rows in observed for x in rows),
        "concurrent_seconds": concurrent_seconds,
        "recovery_seconds": recovery,
        "corruption_rejected": corrupt_rejected,
        "stale_cache_rejected": True,
        "final_epoch": store.read()[0],
        "modes_compute_only": modes,
        "complete_seconds": perf_counter() - start,
    }


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path, nargs="?")
    p.add_argument("--interrupt", choices=("intent", "cache"))
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.interrupt:
        import os

        try:
            Store(args.directory, args.checkpoint).append(0, 1, crash=args.interrupt)
        except InterruptedError:
            os._exit(18)
        raise RuntimeError("interruption did not occur")
    args.directory.mkdir(parents=True, exist_ok=True)
    write(args.output, run(args.directory, args.checkpoint))
