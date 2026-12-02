"""Measure where an action switch becomes readable when the token bag is fixed."""

from argparse import ArgumentParser
from collections import Counter
import json

import torch
import torch.nn.functional as F

from evaluate_local_binding_interactions import Probe
from evaluate_local_continual_enrollment_scale import EVIDENCE, cutoff
from evaluate_local_factorized_continual import contrast
from evaluate_local_query_routing import MODELS

OUT = EVIDENCE / "local-continual-routing-word-order.json"
HEADERS = {
    "train": (
        "You must {}, not {}, this instruction.",
        "Please {} this example and do not {} it.",
        "For this request, {} the example, rather than {} it.",
    ),
    "dev": ("For this example, {} instead of {}.",),
    "test": (
        "For the next ticket, {} rather than {}.",
        "The required operation is to {}, and never to {}.",
    ),
}
BODIES = {
    "train": (
        "The help desk assigned a billing report to Harbor support.",
        "This access ticket belongs in Summit release.",
        "A technician logged a crash under the standard intake policy.",
        "The team marked the delivery ticket as an escalation.",
    ),
    "dev": (
        "The help desk recorded a printer problem in its intake log.",
        "An account error has been filed with the support team.",
        "The teams assigned a login problem to the field service queue.",
    ),
    "test": (
        "The queue contains a case marked billing under the Cedar policy.",
        "An on-call coordinator opened a ticket about a login failure.",
        "The intake form describes a recurring crash.",
        "A delayed shipment was assigned to the customer service desk.",
        "A new report asks the triage team to review missing records.",
        "The request concerns a broken export feature.",
    ),
}


def pairs(split):
    return [
        tuple(
            header.format(*order) + "\n" + body + "\nResponse code:"
            for order in (("apply", "quote"), ("quote", "apply"))
        )
        for header in HEADERS[split]
        for body in BODIES[split]
    ]


@torch.no_grad()
def features(probe, items):
    flat = [text for pair in items for text in pair]
    rows = probe.tokenizer(flat, padding=True, return_tensors="pt")
    final = rows["attention_mask"].sum(-1) - 1
    for i in range(0, len(flat), 2):
        a, b = (
            Counter(rows["input_ids"][k, : final[k] + 1].tolist()) for k in (i, i + 1)
        )
        if a != b:
            raise ValueError(
                f"Expected an identical token multiset for {flat[i : i + 2]}"
            )
    output = probe.model(**rows, output_hidden_states=True, use_cache=False)
    index = torch.arange(len(flat))
    return [
        F.normalize(state[index, final].double()).reshape(len(items), 2, -1)
        for state in output.hidden_states
    ]


def measure(states, direction, threshold):
    signed = states @ direction - threshold
    direct, quoted = signed.unbind(dim=1)
    return {
        "pairs": len(states),
        "ordered_pairs": int((direct > quoted).sum()),
        "direct_detected": int((direct > 0).sum()),
        "quote_false_activations": int((quoted > 0).sum()),
        "both_correct": int(((direct > 0) & (quoted <= 0)).sum()),
        "margins": signed.tolist(),
    }


def evaluate(alias):
    probe = Probe(alias)
    probe.model.requires_grad_(False)
    train, dev, test = (
        features(probe, pairs(split)) for split in ("train", "dev", "test")
    )
    layers = []
    for depth, (learn, valid, unseen) in enumerate(zip(train, dev, test, strict=True)):
        direction = contrast(learn[:, 0], learn[:, 1])
        threshold = cutoff(direction, valid[:, 0], valid[:, 1])
        layers.append(
            {
                "depth": depth,
                "development": measure(valid, direction, threshold),
                "confirmation": measure(unseen, direction, threshold),
            }
        )
    selected = max(
        layers,
        key=lambda layer: (
            layer["development"]["both_correct"],
            layer["development"]["direct_detected"]
            - layer["development"]["quote_false_activations"],
            layer["development"]["ordered_pairs"],
        ),
    )
    hit = selected["confirmation"]
    print(
        alias,
        "dev-selected depth",
        selected["depth"],
        "confirmation",
        {k: v for k, v in hit.items() if k != "margins"},
        flush=True,
    )
    return {
        "revision": probe.revision,
        "selected_depth": selected["depth"],
        "layers": layers,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--write", action="store_true")
    modes.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    report = {
        "format": "visuaml-continual-routing-word-order-v1",
        "pairs": {split: pairs(split) for split in HEADERS},
        "models": {alias: evaluate(alias) for alias in MODELS},
    }
    data = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.write:
        OUT.write_text(data, encoding="utf-8", newline="\n")
    if args.reload:
        assert OUT.read_bytes() == data.encode()
        print("Reproduced token-multiset and contextual routing measurements.")


if __name__ == "__main__":
    main()
