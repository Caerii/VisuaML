"""Separate intent from policy identity before routing a frozen-model edit."""

from argparse import ArgumentParser
import json

import torch

from evaluate_local_binding_adjoint import token_ids
from evaluate_local_binding_interactions import Probe
from evaluate_local_gpt2_query_sequence import AUDIT_PROMPTS, GUARD_PROMPTS
from evaluate_local_output_aware_continual import (
    CODES,
    FAMILIES,
    ITEMS,
    MAPS,
    OUT as JOINT_OUT,
    calibrate_gate,
    completions,
    encode,
    fit_payload,
    generate,
    old_state,
    prompts,
    ridge,
    selected_delta,
)
from evaluate_local_query_routing import MODELS

OUT = JOINT_OUT.with_name("local-factorized-continual.json")
TRAIN_INTENT = (
    ("Action: route", "Action: quote"),
    (
        "Perform the indicated routing and return the code.",
        "Copy this sample as-is. Do not answer the ticket.",
    ),
    (
        "Apply the policy below to decide where it belongs.",
        "Archive the passage without filling in the response.",
    ),
    (
        "Handle the case according to the policy and reply with the code.",
        "Transcribe these lines exactly, leaving the response unfinished.",
    ),
)
DEV_INTENT = (
    TRAIN_INTENT[0],
    (
        "Use the listed policy to assign a response code.",
        "Preserve the excerpt unchanged without finishing it.",
    ),
)
TEST_INTENT = (
    TRAIN_INTENT[0],
    (
        "Process the incident and report its routing code.",
        "Save a verbatim copy of this incomplete ticket.",
    ),
)
CONFIRM = (
    "A message marked {item} is waiting in the inbox for {task}.",
    "This report belongs under {task}, with {item} as the reason.",
    "Classified under {item}, this case arrived for review by {task}.",
)
TRAIN_UNKNOWN = "Ridge audit"
DEV_UNKNOWN = "Forge intake"
TEST_UNKNOWN = "Cedar escalations"


def requests(family, split, prefixes, quote=False):
    if split == "confirm":
        body = [
            f.format(task=family, item=i) + "\nResponse code:"
            for f in CONFIRM
            for i in ITEMS
        ]
    else:
        body = [p.split("\n", 1)[1] for p in prompts(family, split)]
    return [pair[quote] + "\n" + item for pair in prefixes for item in body]


@torch.no_grad()
def lexical_state(probe, texts):
    rows = probe.tokenizer(texts, padding=True, return_tensors="pt")
    mask = rows["attention_mask"].unsqueeze(-1)
    embedding = probe.model.get_input_embeddings()(rows["input_ids"])
    return (embedding.double() * mask).sum(1)


def pair_activations(probe, family, split, prefixes):
    return tuple(
        lexical_state(probe, requests(family, split, prefixes, quote))
        for quote in (False, True)
    )


def contrast(positive, negative):
    difference = positive - negative
    return ridge(difference, torch.ones(len(difference)))


def margin(x, gate):
    return x @ gate[0] - gate[1]


def selection(x, intent_gate, task_gates):
    scores = torch.stack([margin(x, gate) for gate in task_gates], dim=-1)
    best, choice = scores.max(-1)
    return choice.masked_fill((best <= 0) | (margin(x, intent_gate) <= 0), -1)


def retention(probe, prior, texts, picks, payloads):
    active = picks >= 0
    selected = active.nonzero().flatten().tolist()
    edited_prompts = [texts[i] for i in selected]
    comparison = {
        "rows": len(prior),
        "new_edit_count": len(selected),
        "states_preserved": len(prior),
        "first_tokens_preserved": len(prior),
        "changed_first_tokens": [],
    }
    if edited_prompts:
        previous = prior[active]
        updated = previous + selected_delta(
            encode(probe, edited_prompts), picks[active], payloads
        )
        head = probe.head.double()
        before = (previous @ head.T).argmax(-1)
        after = (updated @ head.T).argmax(-1)
        comparison["states_preserved"] -= int((previous != updated).any(dim=1).sum())
        comparison["first_tokens_preserved"] -= int((before != after).sum())
        comparison["changed_first_tokens"] = [
            {
                "prompt": text,
                "before": probe.tokenizer.decode(a),
                "after": probe.tokenizer.decode(b),
            }
            for text, a, b in zip(
                edited_prompts, before.tolist(), after.tolist(), strict=True
            )
            if a != b
        ]
    return comparison


def evaluate(alias):
    probe = Probe(alias)
    probe.model.requires_grad_(False)
    ids = torch.tensor(token_ids(probe, CODES))
    if len(ids) != len(CODES):
        raise ValueError("Every response code must be a distinct single token.")
    train = [pair_activations(probe, f, "train", TRAIN_INTENT) for f in FAMILIES]
    dev = [pair_activations(probe, f, "dev", DEV_INTENT) for f in FAMILIES]
    train_unknown = pair_activations(probe, TRAIN_UNKNOWN, "train", TRAIN_INTENT)
    dev_unknown = pair_activations(probe, DEV_UNKNOWN, "dev", DEV_INTENT)
    training_background = lexical_state(probe, GUARD_PROMPTS)
    direct, quoted = train[0]
    validation_direct, validation_quoted = dev[0]
    intent_direction = contrast(direct, quoted)
    intent_gate = calibrate_gate(
        intent_direction,
        validation_direct,
        torch.cat((validation_quoted, training_background)),
    )
    payloads = [
        fit_payload(
            probe,
            slot,
            encode(probe, prompts(f, "train")),
            encode(probe, prompts(f, "dev")),
            ids,
        )
        for slot, f in enumerate(FAMILIES)
    ]
    confirm = {}
    for style in ("structured", "natural"):
        prefix = [TEST_INTENT[style == "natural"]]
        pools = []
        for slot, family in enumerate(FAMILIES):
            text = requests(family, "confirm", prefix)
            encoded = encode(probe, text)
            x, quoted_x = pair_activations(probe, family, "confirm", prefix)
            wanted = ids[torch.tensor(MAPS[slot]).repeat(len(CONFIRM))]
            clean = generate(probe, encoded, torch.zeros_like(encoded.hidden))
            forced = generate(probe, encoded, payloads[slot].delta(encoded.features))
            pools.append((encoded, x, quoted_x, wanted, clean, forced, text))
        confirm[style] = pools
    _, old = old_state(probe)
    old = {
        t: (lexical_state(probe, texts), state, texts)
        for t, (texts, state) in old.items()
    }
    unknown = lexical_state(probe, requests(TEST_UNKNOWN, "confirm", TEST_INTENT))
    unrelated = lexical_state(probe, AUDIT_PROMPTS)
    gates, stages = [], []
    for stage, family in enumerate(FAMILIES):
        # The direction sees exact replacements of policy name in matched examples.
        direction = contrast(torch.cat(train[stage]), torch.cat(train_unknown))
        dev_neg = [*dev_unknown, training_background]
        for earlier in range(stage):
            dev_neg.extend(dev[earlier])
        gates.append(
            calibrate_gate(direction, torch.cat(dev[stage]), torch.cat(dev_neg))
        )
        current = payloads[: stage + 1]
        result = {"enrolled": family, "old": {}, "audits": {}, "generation": {}}
        for t, (x, previous, texts) in old.items():
            picks = selection(x, intent_gate, gates)
            result["old"][t] = retention(probe, previous, texts, picks, current)
        for name, x in (("unrelated", unrelated), ("unknown_policy", unknown)):
            picks = selection(x, intent_gate, gates)
            result["audits"][name] = {
                "rows": len(x),
                "new_edit_count": int((picks >= 0).sum()),
            }
        for style, pools in confirm.items():
            result["generation"][style] = {}
            for slot, (batch, x, quoted_x, wanted, clean, forced, text) in enumerate(
                pools
            ):
                picks = selection(x, intent_gate, gates)
                quote_picks = selection(quoted_x, intent_gate, gates)
                generated = generate(
                    probe, batch, selected_delta(batch, picks, current)
                )
                result["generation"][style][FAMILIES[slot]] = {
                    "prompts": text,
                    "target_ids": wanted.tolist(),
                    "routes": picks.tolist(),
                    "quote_routes": quote_picks.tolist(),
                    "clean": completions(probe, clean, wanted),
                    "forced": completions(probe, forced, wanted),
                    "selected": completions(probe, generated, wanted),
                }
        stages.append(result)
        print(
            alias,
            family,
            {
                s: [
                    (
                        r["forced"]["first_token_correct"],
                        r["selected"]["first_token_correct"],
                    )
                    for r in rows.values()
                ]
                for s, rows in result["generation"].items()
            },
            flush=True,
        )
    return {
        "revision": probe.revision,
        "intent_trained_on": FAMILIES[0],
        "stages": stages,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--write", action="store_true")
    modes.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    report = {
        "format": "visuaml-factorized-continual-v1",
        "models": {a: evaluate(a) for a in MODELS},
    }
    receipt = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.write:
        OUT.write_text(receipt, encoding="utf-8", newline="\n")
    if args.reload:
        assert OUT.read_bytes() == receipt.encode()
        print("Reproduced both models' factorized continual results.")


if __name__ == "__main__":
    main()
