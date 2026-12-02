"""Isolate support recognition from policy ranking on the saved scale fixture."""

from argparse import ArgumentParser
from collections import Counter
import json
import re

import torch

from evaluate_local_binding_adjoint import token_ids
from evaluate_local_binding_interactions import Probe
from evaluate_local_continual_enrollment_scale import (
    CODES,
    OUT as SCALE,
    action_detectors,
    lexical_state,
    policy_scores,
)

OUT = SCALE.with_name("local-continual-routing-scope-ablation.json")


def literal_candidates(cases, names):
    pattern = re.compile(r"\b(" + "|".join(re.escape(n) for n in names) + r")\b", re.I)
    slots = {name.casefold(): i for i, name in enumerate(names)}
    result = []
    for case in cases:
        seen = {slots[x.casefold()] for x in pattern.findall(case["text"])}
        result.append(seen.pop() if len(seen) == 1 else -1)
    return torch.tensor(result)


def summarize(cases, candidates, active, base, forced, wanted):
    direct = torch.tensor([row["policy"] >= 0 for row in cases])
    expected = torch.tensor([row["policy"] for row in cases])
    names = candidates >= 0
    right = active & names & (candidates == expected)
    wrong = active & names & direct & (candidates != expected)
    if wrong.any():
        raise ValueError("A request names an unexpected policy.")
    first = torch.where(right, forced, base)
    abstention = Counter(
        row["kind"]
        for row, on in zip(cases, (active & names & ~direct).tolist(), strict=True)
        if on
    )
    return {
        "action_only_accepts": int((direct & active).sum()),
        "correct_named_routes": int(right.sum()),
        "correct_first_tokens": int(((first == wanted) & direct).sum()),
        "protected_activations": dict(abstention),
    }


@torch.no_grad()
def evaluate(alias, names, row):
    probe = Probe(alias)
    if probe.revision != row["revision"]:
        raise ValueError("Scale receipt checkpoint mismatch.")
    cases = row["cases"]
    expected = torch.tensor([case["policy"] for case in cases])
    direct = expected >= 0
    ids = token_ids(probe, CODES)
    wanted = torch.tensor(
        [ids[case["label"]] if case["label"] >= 0 else -1 for case in cases]
    )
    text = [case["text"] for case in cases]
    states = lexical_state(probe, text)
    values, ranks = policy_scores(probe, names, states).max(-1)
    identity_correct = int((direct & (values > 0) & (ranks == expected)).sum())
    candidates = literal_candidates(cases, names)
    gates = action_detectors(probe, names[0])
    base, forced = torch.tensor(row["base"]), torch.tensor(row["forced"])
    arms = {
        arm: summarize(
            cases, candidates, (states @ direction) > threshold, base, forced, wanted
        )
        for arm, (direction, threshold) in gates.items()
        if arm in ("reuse", "scratch")
    }
    print(
        alias,
        "identity ranking without the action gate",
        identity_correct,
        arms,
        flush=True,
    )
    return {
        "revision": probe.revision,
        "identity_only_correct": identity_correct,
        "literal_scope": arms,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--write", action="store_true")
    modes.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    scale = json.loads(SCALE.read_bytes())
    result = {
        "format": "visuaml-continual-routing-scope-ablation-v1",
        "kind": "post-hoc same-fixture diagnostic",
        "models": {
            alias: evaluate(alias, scale["policy_names"], row)
            for alias, row in scale["models"].items()
        },
    }
    data = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.write:
        OUT.write_text(data, encoding="utf-8", newline="\n")
    if args.reload:
        assert OUT.read_bytes() == data.encode()
        print("Reproduced the routing scope ablation.")


if __name__ == "__main__":
    main()
