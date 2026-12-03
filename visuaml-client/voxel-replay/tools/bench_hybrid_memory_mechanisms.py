"""Causal swaps of the hybrid read gate and its context sensitivity."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from train_hybrid_editable_memory import SEEDS, HybridMemory, episode, evaluate


def run(checkpoint):
    torch.set_num_threads(1)
    native = torch.load(checkpoint, map_location="cpu", weights_only=True)
    rows = []
    for seed in SEEDS:
        bases = {name: native[f"{seed}:{name}"] for name in ("recall", "local", "cross_context")}
        g = torch.Generator().manual_seed(seed + 962860)
        held = [episode(g, 14, 1.25) for _ in range(24)]
        for model_name, changes in (
                ("recall", {}), ("local", {}), ("cross_context", {}),
                ("recall", {"attention_weight": bases["cross_context"]["attention_weight"]}),
                ("cross_context", {"attention_weight": bases["recall"]["attention_weight"]}),
                ("cross_context", {"nuisance": bases["recall"]["nuisance"]}),
                ("local", {"nuisance": bases["cross_context"]["nuisance"]})):
            state = {**bases[model_name], **changes}
            model = HybridMemory().eval()
            model.load_state_dict(state)
            rows.append({"seed": seed, "model": model_name, "swapped_parameters": list(changes),
                         "attention_fraction": float(state["attention_weight"].sigmoid()),
                         "nuisance_gain": float(F.softplus(state["nuisance"])),
                         "four_write": evaluate(model, held, 4)})
    return {"checkpoint_sha256": sha256(checkpoint.read_bytes()).hexdigest(),
            "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(), "rows": rows}


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2, allow_nan=False) + "\n", encoding="utf8")
