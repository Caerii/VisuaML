"""Plan and execute independently learned edits through checked token interfaces."""

from argparse import ArgumentParser
from dataclasses import dataclass
import itertools
import json

import torch
import torch.nn.functional as F

from evaluate_local_binding_adjoint import token_ids
from evaluate_local_binding_interactions import Probe
from evaluate_local_continual_edit_composition import (
    DEST,
    DISPATCH_MAP,
    QUEUE_MAP,
    continuation,
    payloads,
    stage_text,
)
from evaluate_local_continual_enrollment_scale import EVIDENCE
from evaluate_local_output_aware_continual import (
    CODES,
    GAINS,
    ITEMS,
    Payload,
    encode,
    ridge,
)
from evaluate_local_query_routing import MODELS
from motif_index import CONTINUAL_COMPOSITION_SIGNATURE, MotifIndex, load_catalog

OUT = EVIDENCE / "local-continual-typed-workflow.json"
TYPES = ("ticket category", "queue code", "dispatch code", "service seal")
SEAL = ("river", "cloud", "stone")
VALUES = (ITEMS, CODES, DEST, SEAL)
MAPS = (QUEUE_MAP, DISPATCH_MAP, (1, 0, 2))
THIRD = {
    "train": ("The dispatch code is {}.", "The dispatch ledger lists label {}."),
    "dev": ("The routing process emitted {}.", "Use the dispatch marker {}."),
    "test": (
        "Production used the dispatch label {}.",
        "The registered dispatch value is {}.",
    ),
}
GOALS = ((0, 3), (1, 3), (0, 2), (2, 0), (0, 4))
NAMES = (*TYPES, "archive tag")
FIT_GOALS = [
    (u, v) for u, v in itertools.permutations(range(4), 2) if (u, v) not in GOALS
]
FIT_GOAL_FORMS = (
    "The workflow starts with a {} and needs a {} at the end.",
    "Use a {} as the input and compute a {} as the result.",
)
HELD_GOAL_FORMS = (
    "Given a {}, produce a {}.",
    "What workflow converts a {} into a {}?",
)
HELD_STEPS = (
    (
        "The escalation form marked the request as {}.",
        "The incoming case has category {}.",
    ),
    (
        "The dispatch service received queue label {}.",
        "The upstream system returned queue marker {}.",
    ),
)


@dataclass(frozen=True)
class Edge:
    name: str
    source: int
    target: int


EDGES = (Edge("queue", 0, 1), Edge("dispatch", 1, 2), Edge("seal", 2, 3))
ORACLE = {
    (0, 3): EDGES,
    (1, 3): EDGES[1:],
    (0, 2): EDGES[:2],
    (2, 0): (),
    (0, 4): (),
}


def plan(edges, source, target):
    frontier = [(source, ())]
    for _ in range(3):
        candidates = []
        solutions = []
        for port, path in frontier:
            visited = {source, *(step.target for step in path)}
            for edge in edges:
                if edge.source != port or edge.target in visited:
                    continue
                chain = (*path, edge)
                if edge.target == target:
                    solutions.append(chain)
                else:
                    candidates.append((edge.target, chain))
        if solutions:
            return (solutions[0], "ready") if len(solutions) == 1 else ((), "ambiguous")
        frontier = candidates
    return (), "unreachable"


def stage_prompt(stage, form, value):
    if stage == 2:
        return f"Action: stamp\n{form.format(value)}\nService seal:"
    return stage_text(stage, form, value)


def train_third(probe, ids):
    def examples(split):
        return encode(
            probe, [stage_prompt(2, f, v) for f in THIRD[split] for v in DEST]
        )

    train, dev = examples("train"), examples("dev")
    labels = torch.tensor(MAPS[2]).repeat(2)
    predictor = ridge(train.features, F.one_hot(labels, len(ids)))
    vectors = probe.head[ids].double()
    lift = torch.linalg.solve(vectors @ vectors.T, vectors)
    unit = (dev.features @ predictor @ lift).float()
    shifted = dev.hidden[None, :, :] + torch.tensor(GAINS)[:, None, None] * unit
    dev_correct = (((shifted @ probe.head.T).argmax(-1)) == ids[labels]).sum(1)
    return Payload(predictor, lift, GAINS[int(dev_correct.argmax())])


def learn_goals(probe, queries):
    fit = [
        (form.format(NAMES[u], NAMES[v]), u, v)
        for form in FIT_GOAL_FORMS
        for u, v in FIT_GOALS
    ]
    x = encode(probe, [r[0] for r in fit]).features
    test = encode(probe, queries).features
    ends = [torch.tensor([r[port] for r in fit]) for port in (1, 2)]
    return torch.stack(
        [
            (test @ ridge(x, F.one_hot(labels, len(TYPES)))).argmax(-1)
            for labels in ends
        ],
        dim=1,
    ).tolist()


def names(path):
    return [e.name for e in path]


def validate_path(path, source, target):
    if not path or path[-1].target != target:
        return False
    return path[0].source == source and all(
        a.target == b.source for a, b in zip(path, path[1:])
    )


def execute(probe, path, goal, ids, edits, form, fault=False):
    if not validate_path(path, *goal):
        return {"status": "no-plan", "cases": []}
    first = goal[0]
    indices = torch.arange(len(ids[first]))
    tokens = ids[first]
    trace = [[] for _ in indices]
    expected = indices.clone()
    complete_gold = torch.ones(len(indices), dtype=torch.bool)
    for step, edge in enumerate(path):
        stage = edge.source
        forms = THIRD["test"] if stage == 2 else HELD_STEPS[stage]
        prompts = [
            stage_prompt(
                stage,
                forms[form],
                VALUES[stage][int(torch.where(ids[stage] == token)[0][0])],
            )
            for token in tokens
        ]
        native = continuation(probe, encode(probe, prompts), edits[stage])[:, 0]
        expected = torch.tensor(MAPS[stage])[expected]
        correct = native == ids[edge.target][expected]
        complete_gold[indices] &= correct
        emitted = native.clone()
        if fault and step == 0:
            emitted[:] = ids[0][0]
        in_type = (emitted[:, None] == ids[edge.target]).any(1)
        for j, row in enumerate(indices.tolist()):
            trace[row].append(
                {
                    "module": edge.name,
                    "input": int(tokens[j]),
                    "native": int(native[j]),
                    "emitted": int(emitted[j]),
                    "expected": int(ids[edge.target][expected[j]]),
                    "valid_type": bool(in_type[j]),
                    "prompt": prompts[j],
                }
            )
        indices, tokens, expected = (
            indices[in_type],
            emitted[in_type],
            expected[in_type],
        )
        if not len(indices):
            break
    return {
        "status": "executed",
        "completed": len(indices),
        "correct_final": int((tokens == ids[goal[1]][expected]).sum())
        if len(indices)
        else 0,
        "all_steps_correct": int(complete_gold[indices].sum()),
        "cases": trace,
    }


@torch.no_grad()
def evaluate(alias, index):
    probe = Probe(alias)
    probe.model.requires_grad_(False)
    ids = [torch.tensor(token_ids(probe, vocab)) for vocab in VALUES]
    if any(len(group) != 3 for group in ids):
        raise ValueError("Expected three distinct native tokens at each port.")
    if len(set(torch.cat(ids).tolist())) != 12:
        raise ValueError("Interface token domains must be disjoint.")
    edits = [
        payloads(probe, 0, ids[1])[3],
        payloads(probe, 1, ids[2])[3],
        train_third(probe, ids[3]),
    ]
    prompts = [
        form.format(NAMES[u], NAMES[v]) for form in HELD_GOAL_FORMS for u, v in GOALS
    ]
    predictions = learn_goals(probe, prompts)
    records = index.find(
        signature=CONTINUAL_COMPOSITION_SIGNATURE, tags=(f"model:{alias}",)
    )
    if len(records) != 1:
        raise ValueError("Missing pinned composition motif.")
    results = []
    cache = {}
    for i, (goal, inferred, prompt) in enumerate(
        zip(GOALS * len(HELD_GOAL_FORMS), predictions, prompts, strict=True)
    ):
        supplied = ORACLE[goal]
        typed, status = plan(EDGES, *goal)
        guessed, guess_status = plan(EDGES, *inferred)
        assert typed == supplied
        form = i // len(GOALS)
        arms = {}
        for name, path in (
            ("oracle", supplied),
            ("typed", typed),
            ("learned", guessed),
        ):
            key = goal, form, path
            if key not in cache:
                cache[key] = execute(probe, path, goal, ids, edits, form)
            arms[name] = {
                "modules": names(path),
                "schedule_correct": path == supplied,
                **cache[key],
            }
        results.append(
            {
                "goal": goal,
                "prompt": prompt,
                "inferred": inferred,
                "typed_plan": status,
                "learned_plan": guess_status,
                "arms": arms,
            }
        )
    _, empty = plan((), 0, 3)
    _, new_only = plan(EDGES[-1:], 0, 3)
    _, ambiguous = plan((*EDGES, Edge("review-queue", 0, 1)), 0, 3)
    assert empty == new_only == "unreachable" and ambiguous == "ambiguous"
    assert not validate_path(tuple(reversed(EDGES)), 0, 3)
    fault = execute(probe, EDGES, (0, 3), ids, edits, 0, fault=True)
    assert fault["completed"] == 0 and all(
        len(t) == 1 and not t[0]["valid_type"] for t in fault["cases"]
    )
    print(
        alias,
        [
            (
                r["goal"],
                r["arms"]["typed"].get("all_steps_correct", 0),
                r["arms"]["learned"]["schedule_correct"],
            )
            for r in results
        ],
        flush=True,
    )
    return {
        "revision": probe.revision,
        "source_motif": records[0].key,
        "workflows": results,
        "controls": {
            "empty": empty,
            "new_only": new_only,
            "ambiguous": ambiguous,
            "reverse_order_admitted": False,
            "invalid_intermediate": fault,
        },
    }


def main():
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--write", action="store_true")
    modes.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    index = MotifIndex(load_catalog())
    report = {
        "format": "visuaml-continual-typed-workflow-v1",
        "types": NAMES,
        "contracts": [vars(e) for e in EDGES],
        "models": {a: evaluate(a, index) for a in MODELS},
    }
    data = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.write:
        OUT.write_text(data, encoding="utf-8", newline="\n")
    if args.reload:
        assert data.encode() == OUT.read_bytes()
        print("Reproduced typed plans and native workflow traces.")


if __name__ == "__main__":
    main()
