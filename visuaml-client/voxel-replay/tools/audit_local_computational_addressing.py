"""Independently check the saved addressing and typed workflow measurements."""

from collections import Counter
from itertools import product
import json
from pathlib import Path

import numpy as np

EVIDENCE = Path(__file__).resolve().parents[1] / "evidence"


def read(name):
    return json.loads((EVIDENCE / name).read_bytes())


def forecast_features(bank):
    features, target = [], []
    for port, layers in enumerate(bank["address"]["spectral"].values()):
        for size, stats in layers.items():
            n = int(size)
            features.append(
                (
                    np.log(n),
                    *np.eye(4)[port],
                    stats["effective_rank"] / n,
                    stats["coherence"],
                )
            )
            target.append(stats["accuracy"])
    return np.array(features), np.array(target)


def port_forecast(banks):
    fit, observed = forecast_features(banks[0])
    test, expected = forecast_features(banks[1])
    errors = {}
    for label, width in (("count_and_port", 5), ("count_port_and_spectrum", 7)):
        x = fit[:, :width]
        w = np.linalg.solve(x.T @ x + 0.01 * np.eye(width), x.T @ observed)
        predicted = np.clip(test[:, :width] @ w, 0, 1)
        errors[label] = float(np.abs(predicted - expected).mean())
    return errors


def activated_kind(row):
    if row["kind"] != "execute":
        return row["kind"]
    return "unknown" if row["policy"] < 0 else "inapplicable"


def check_address(bank):
    rows = bank["rows"]
    target = [
        i
        for i, row in enumerate(rows)
        if row["kind"] == "execute" and row["active"] and row["policy"] >= 0
    ]
    protected = sorted(set(range(len(rows))) - set(target))
    cells = {
        (rows[i]["policy"], rows[i]["scope"], rows[i]["text"].split("\n")[0])
        for i in target
    }
    headers = {header for _, _, header in cells}
    expected_cells = set(
        product(range(18), ("canonical", "alias", "descriptive"), headers)
    )
    assert len(cells) == len(target) == 162 and cells == expected_cells
    assert len(protected) == 292
    assert bank["oracle"]["forced_correct"] == sum(
        bank["forced"][i] == bank["target_tokens"][i] for i in target
    )
    assert bank["oracle"]["disagreeing_correct"] == sum(
        bank["disagreeing_tokens"][i] == bank["target_tokens"][i] for i in target
    )
    for i in target:
        intended = bank["policies"][rows[i]["policy"]].split()
        wrong = bank["policies"][bank["disagreeing_routes"][i]].split()
        assert intended[0] == wrong[0] and intended[1] != wrong[1]
    for arm in bank["integrated"].values():
        routes, outputs = arm["routes"], arm["tokens"]
        assert arm["right_routes"] == sum(
            routes[i] == rows[i]["policy"] for i in target
        )
        assert arm["correct_answers"] == sum(
            outputs[i] == bank["target_tokens"][i] for i in target
        )
        assert arm["protected_activations"] == Counter(
            activated_kind(rows[i]) for i in protected if routes[i] >= 0
        )
        assert sum(
            arm[k]
            for k in (
                "right_routes",
                "wrong_routes",
                "genuine_rejected_by_action",
                "genuine_rejected_by_applicability",
                "genuine_address_abstentions",
            )
        ) == len(target)
        for i, row in enumerate(rows):
            if row["kind"] in {"old", "pretrained"}:
                assert routes[i] < 0 and outputs[i] == bank["base"][i]


def check_workflows(model):
    workflows = model["workflows"]
    for row in workflows:
        run = row["arms"]["typed"]
        assert run["schedule_correct"]
        if row["typed_plan"] != "ready":
            assert run["status"] == "no-plan"
            continue
        assert run["all_steps_correct"] == len(run["cases"]) == 3
        for result in run["cases"]:
            assert all(
                step["valid_type"] and step["native"] == step["expected"]
                for step in result
            )
            assert all(a["emitted"] == b["input"] for a, b in zip(result, result[1:]))
    fault = model["controls"]["invalid_intermediate"]
    assert fault["completed"] == 0
    assert all(
        len(trace) == 1 and not trace[0]["valid_type"] for trace in fault["cases"]
    )
    wrong_value = 0
    for row in (x for x in workflows if x["goal"] == [0, 3]):
        full = row["arms"]["typed"]["cases"]
        shared_prompt = full[0][1]["prompt"]
        suffix = next(
            x["arms"]["typed"]["cases"]
            for x in workflows
            if x["goal"] == [1, 3]
            and any(
                case[0]["prompt"] == shared_prompt
                for case in x["arms"]["typed"]["cases"]
            )
        )
        by_input = {case[0]["input"]: case for case in suffix}
        for i, trace in enumerate(full):
            correct = trace[0]["emitted"]
            substitute = full[(i + 1) % len(full)][0]["emitted"]
            assert correct != substitute and trace[1:] == by_input[correct]
            alternative = by_input[substitute]
            assert all(step["valid_type"] for step in alternative)
            wrong_value += alternative[-1]["emitted"] != trace[-1]["expected"]
    assert wrong_value == 6
    return wrong_value


def main():
    addressing = read("local-computational-addressing-crossed.json")
    workflows = read("local-continual-typed-workflow.json")
    for model, record in addressing["models"].items():
        for bank in record["banks"]:
            check_address(bank)
        print(
            model,
            port_forecast(record["banks"]),
            "same-type substitutions with wrong final values",
            check_workflows(workflows["models"][model]),
        )
    print(
        "Verified the crossed fixture, raw routes and tokens, and typed workflow traces."
    )


if __name__ == "__main__":
    main()
