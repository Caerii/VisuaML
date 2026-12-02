"""Measure whether the earlier-span replacement changes the probability of its seam."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from .backend import Backend
from .common import CHECKPOINTS, TAIL, WINDOW, read, save


@torch.no_grad()
def seam(directory, alias, device):
    m = read(directory / "manifest.json.gz")["rows"]
    model = Backend(alias, device)
    index = WINDOW - TAIL
    diff = []
    for start in range(0, len(m), 32):
        rows = m[start : start + 32]
        logps = []
        for k in ("clean", "donor"):
            ids = model.tensor([r["models"][alias][k][: index + 1] for r in rows])
            h = model.model(**model.encoding(ids)).last_hidden_state[
                :, index - 1 : index
            ]
            logps.append(model.nll(model.logp(h), ids[:, index : index + 1]).flatten())
        diff.extend((logps[1] - logps[0]).tolist())
    return {
        "words": len(diff),
        "donor_minus_clean_seam_bits": float(np.mean(diff)),
        "by_story_mean": {
            k: float(
                np.mean([x for r, x in zip(m, diff, strict=True) if r["story"] == k])
            )
            for k in sorted({r["story"] for r in m})
        },
    }


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    out = {alias: seam(args.directory, alias, args.device) for alias in CHECKPOINTS}
    save(args.directory / "seam.json", out)
    print(out, flush=True)
