"""Recreate and perturb the archived forced failures without changing the old fit."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import torch

from evaluate_local_binding_interactions import Probe
from evaluate_local_computational_addressing import Policy
from evaluate_local_semantic_compilation import Example, intervention, repr_features
from evaluate_local_query_routing import MODELS

VOXEL = Path(__file__).resolve().parents[1]
REPO = VOXEL.parents[1]
OUT = VOXEL / "evidence" / "local-crossed-edit-diagnosis.json"
SOURCE = VOXEL / "evidence" / "local-computational-addressing-crossed.json"
PIN = "ec23f235b9b8beedacdf1e259b3a3fb1d710c65d"


def source_fixture():
    pinned = subprocess.check_output(
        ["git", "show", f"{PIN}:{SOURCE.relative_to(REPO).as_posix()}"], cwd=REPO
    )
    if pinned != SOURCE.read_bytes().replace(b"\r\n", b"\n"):
        raise ValueError("The historical crossed confirmation changed.")
    return json.loads(pinned), sha256(pinned).hexdigest()


def assess(alias, archived):
    probe = Probe(alias)
    probe.model.requires_grad_(False)
    assert probe.revision == archived["revision"]
    results = []
    for bank in archived["banks"]:
        policies = tuple(Policy(*p.rsplit(" ", 1)) for p in bank["policies"])
        selected, success_count = [], 0
        for i, row in enumerate(bank["rows"]):
            if row["kind"] != "execute" or not row["active"] or row["policy"] < 0:
                continue
            if bank["forced"][i] == bank["target_tokens"][i]:
                success_count += 1
                if success_count > 6:
                    continue
            selected.append(i)
        rows = [
            Example(row["text"], (), row["policy"], row["category"], "historical-audit")
            for row in (bank["rows"][i] for i in selected)
        ]
        _, states = repr_features(probe, [r.text for r in rows])
        audit = intervention(probe, rows, states, policies)
        assert audit["targets"] == [bank["target_tokens"][i] for i in selected]
        assert audit["models_outputs"]["forced"] == [
            bank["forced"][i] for i in selected
        ]
        assert (
            audit["failures"]["forced_failures"]
            == 162 - bank["oracle"]["forced_correct"]
        )
        results.append(
            {"seed": bank["seed"], "archived_row_numbers": selected, "diagnosis": audit}
        )
        print(alias, bank["seed"], audit["counts"], audit["failures"], flush=True)
    return {"revision": probe.revision, "banks": results}


def main():
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--write", action="store_true")
    modes.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    old, digest = source_fixture()
    models = {a: assess(a, old["models"][a]) for a in MODELS}
    data = (
        json.dumps(
            {
                "format": "visuaml-crossed-edit-diagnosis-v1",
                "source": PIN,
                "sha256": digest,
                "models": models,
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
            "Reproduced every historical forced failure and the intervention controls."
        )


if __name__ == "__main__":
    main()
