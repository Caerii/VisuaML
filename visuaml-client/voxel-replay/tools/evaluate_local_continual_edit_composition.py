"""Compose two independently fitted edits through their native output tokens."""

from argparse import ArgumentParser
import json

import torch
import torch.nn.functional as F

from evaluate_local_binding_adjoint import token_ids
from evaluate_local_binding_interactions import Probe
from evaluate_local_continual_enrollment_scale import EVIDENCE
from evaluate_local_output_aware_continual import (
    CODES,
    GAINS,
    ITEMS,
    Payload,
    completions,
    encode,
    generate,
    ridge,
)
from evaluate_local_query_routing import MODELS

OUT = EVIDENCE / "local-continual-edit-composition.json"
DEST = ("silver", "green", "amber")
QUEUE_MAP = (1, 2, 0)
DISPATCH_MAP = (2, 0, 1)
WORKFLOW = (
    "Action: route\n{body}\nQueue code:",
    "Action: translate\n{body}\nDispatch code:",
)
# Each formatter encloses only the local stage input.
FORMATS = (
    {
        "train": (
            "The ticket category is {}.",
            "This report belongs to the {} category.",
        ),
        "dev": ("Triage this {} issue.", "Classify an incoming {} ticket."),
        "test": (
            "The queue has received a case marked {}.",
            "The intake log classifies the complaint as {}.",
            "A customer filed a ticket about {}.",
            "Forward the case labelled {} to the appropriate queue.",
        ),
    },
    {
        "train": ("The queue is {}.", "The dispatch sheet lists queue {}."),
        "dev": ("Translate the routing label {}.", "The current queue code is {}."),
        "test": (
            "The ticket came back with the routing code {}.",
            "The intake ledger assigned it to queue {}.",
            "Decode the recorded queue label {}.",
            "The previous step produced the queue marker {}.",
        ),
    },
)


def stage_text(stage, form, value):
    return WORKFLOW[stage].format(body=form.format(value))


def split_prompts(stage, split):
    values = ITEMS if stage == 0 else CODES
    return [
        stage_text(stage, form, value)
        for form in FORMATS[stage][split]
        for value in values
    ]


def targets(stage, split, ids):
    mapping = (QUEUE_MAP, DISPATCH_MAP)[stage]
    return ids[torch.tensor(mapping).repeat(len(FORMATS[stage][split]))]


def payloads(probe, stage, ids):
    train = encode(probe, split_prompts(stage, "train"))
    dev = encode(probe, split_prompts(stage, "dev"))
    labels = torch.tensor((QUEUE_MAP, DISPATCH_MAP)[stage]).repeat(
        len(FORMATS[stage]["train"])
    )
    predictor = ridge(train.features, F.one_hot(labels, len(ids)))
    u, s, vh = torch.linalg.svd(predictor, full_matrices=False)
    readout = probe.head[ids].double()
    lift = torch.linalg.solve(readout @ readout.T, readout)
    wanted = targets(stage, "dev", ids)
    results = {}
    for rank in (1, 2, 3):
        truncated = (u[:, :rank] * s[:rank]) @ vh[:rank]
        unit = (dev.features @ truncated @ lift).float()
        shifted = dev.hidden[None, :, :] + torch.tensor(GAINS)[:, None, None] * unit
        correct = (((shifted @ probe.head.T).argmax(-1)) == wanted).sum(-1)
        results[rank] = Payload(truncated, lift, GAINS[int(correct.argmax())])
    return results


def continuation(probe, batch, payload):
    edit = (
        torch.zeros_like(batch.hidden)
        if payload is None
        else payload.delta(batch.features)
    )
    return generate(probe, batch, edit)


@torch.no_grad()
def evaluate(alias):
    probe = Probe(alias)
    probe.model.requires_grad_(False)
    queue_ids = torch.tensor(token_ids(probe, CODES))
    dispatch_ids = torch.tensor(token_ids(probe, DEST))
    if len(queue_ids) != len(CODES) or len(dispatch_ids) != len(DEST):
        raise ValueError("Every code must be a distinct single token in its stage.")
    edits = [
        payloads(probe, stage, ids)
        for stage, ids in enumerate((queue_ids, dispatch_ids))
    ]
    sweep, outputs = {}, []
    for stage, ids in enumerate((queue_ids, dispatch_ids)):
        test = split_prompts(stage, "test")
        batch = encode(probe, test)
        expected = targets(stage, "test", ids)
        variants = {
            rank: continuation(probe, batch, edits[stage].get(rank))
            for rank in range(4)
        }
        outputs.append(variants)
        sweep[str(stage + 1)] = {
            "prompts": test,
            "targets": expected.tolist(),
            "ranks": {
                str(rank): completions(probe, output, expected)
                | {"gain": edits[stage][rank].gain if rank else 0}
                for rank, output in variants.items()
            },
        }
    expected_queue = targets(0, "test", queue_ids)
    final_mapping = [DISPATCH_MAP[k] for k in QUEUE_MAP]
    expected_dispatch = dispatch_ids[
        torch.tensor(final_mapping).repeat(len(FORMATS[0]["test"]))
    ]
    conditions = {
        "clean": (outputs[0][0][:, 0], None),
        "first-only": (outputs[0][3][:, 0], None),
        "second-only": (outputs[0][0][:, 0], edits[1][3]),
        "both": (outputs[0][3][:, 0], edits[1][3]),
        "oracle-intermediate": (expected_queue, edits[1][3]),
    }
    composed = {}
    for name, (intermediate, second) in conditions.items():
        emitted = [
            probe.tokenizer.decode(token).strip() for token in intermediate.tolist()
        ]
        test = [
            stage_text(1, FORMATS[1]["test"][row // len(ITEMS)], code)
            for row, code in enumerate(emitted)
        ]
        batch = encode(probe, test)
        output = continuation(probe, batch, second)
        correct_queue = intermediate == expected_queue
        correct_dispatch = output[:, 0] == expected_dispatch
        composed[name] = {
            "intermediate_tokens": intermediate.tolist(),
            "intermediate_correct": int(correct_queue.sum()),
            "second_stage_prompts": test,
            "output": completions(probe, output, expected_dispatch),
            "both_correct": int((correct_queue & correct_dispatch).sum()),
        }
    print(
        alias,
        {
            a: (
                r["intermediate_correct"],
                r["output"]["first_token_correct"],
                r["both_correct"],
            )
            for a, r in composed.items()
        },
        flush=True,
    )
    return {
        "revision": probe.revision,
        "sweep": sweep,
        "expected_queue_ids": expected_queue.tolist(),
        "expected_dispatch_ids": expected_dispatch.tolist(),
        "composition": composed,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--write", action="store_true")
    group.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    r = {
        "format": "visuaml-local-continual-edit-composition-v1",
        "models": {a: evaluate(a) for a in MODELS},
    }
    receipt = json.dumps(r, indent=2, allow_nan=False) + "\n"
    if args.write:
        OUT.write_text(receipt, encoding="utf-8", newline="\n")
    if args.reload:
        assert OUT.read_bytes() == receipt.encode()
        print("Reproduced composition and rank measurements.")


if __name__ == "__main__":
    main()
