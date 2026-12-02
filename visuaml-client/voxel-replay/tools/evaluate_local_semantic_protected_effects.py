"""Measure the native effect of strict-setting false authorizations."""

from argparse import ArgumentParser
from collections import Counter
import json

import torch

from evaluate_local_binding_adjoint import token_ids
from evaluate_local_binding_interactions import Probe
from evaluate_local_continual_enrollment_scale import make_payloads
from evaluate_local_output_aware_continual import CODES, encode, generate
from evaluate_local_query_routing import MODELS
from evaluate_local_semantic_compilation import OUT as SOURCE, POLICIES, arguments

OUT = SOURCE.with_name("local-semantic-protected-effects.json")


@torch.no_grad()
def evaluate(alias, saved):
    probe = Probe(alias)
    probe.model.requires_grad_(False)
    assert probe.revision == saved["revision"]
    rows = saved["fixtures"]
    allowed = {
        key: [
            i
            for i, (r, on) in enumerate(zip(rows, arm["authorized"][0], strict=True))
            if r["wrappers"] and on
        ]
        for key, arm in saved["parsers"].items()
    }
    affected = sorted({i for indices in allowed.values() for i in indices})
    native = {}
    if affected:
        texts = [rows[i]["text"] for i in affected]
        binding = [arguments(text) for text in texts]
        assert all(x is not None for x in binding)
        ids = torch.tensor(token_ids(probe, CODES))
        payloads = make_payloads(
            probe,
            [p.name for p in POLICIES],
            [p.codes for p in POLICIES],
            ids,
            Counter(),
        )
        batch = encode(probe, texts)
        chosen = torch.cat(
            [
                payloads[p].delta(row[None])
                for row, (p, _) in zip(batch.features, binding, strict=True)
            ]
        )
        clean = generate(probe, batch, torch.zeros_like(batch.hidden))[:, 0]
        edited = generate(probe, batch, chosen)[:, 0]
        native = {
            i: {"policy": p, "base": a, "edited": b}
            for i, (p, _), a, b in zip(
                affected, binding, clean.tolist(), edited.tolist(), strict=True
            )
        }
    arms = {
        k: {
            "false_authorizations": len(indices),
            "native_first_tokens_changed": sum(
                native[i]["base"] != native[i]["edited"] for i in indices
            ),
        }
        for k, indices in allowed.items()
    }
    print(alias, arms, flush=True)
    return {"revision": probe.revision, "arms": arms, "rows": native}


def main():
    parser = ArgumentParser(description=__doc__)
    args = parser.add_mutually_exclusive_group()
    args.add_argument("--write", action="store_true")
    args.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    saved = json.loads(SOURCE.read_bytes())
    data = (
        json.dumps(
            {
                "format": "visuaml-semantic-protected-effects-v1",
                "models": {
                    alias: evaluate(alias, saved["models"][alias]) for alias in MODELS
                },
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    if args.write:
        OUT.write_text(data, encoding="utf-8", newline="\n")
    if args.reload:
        assert OUT.read_bytes() == data.encode()
        print("Reproduced native effects of false protected activations.")


if __name__ == "__main__":
    main()
