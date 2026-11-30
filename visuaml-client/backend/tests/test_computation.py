from dataclasses import replace
import json

import numpy as np
import pytest
import torch

from visuaml.computation import LIMIT, affine_example, import_linear, read_handoff


@pytest.mark.parametrize("shape", [(4, 3), (3, 4), (1, 1), (64, 16)])
def test_rectangular_projection_matches_live_torch_and_gain_bound(shape):
    rows, columns = shape
    layer = torch.nn.Linear(columns, rows, dtype=torch.float64)
    with torch.no_grad():
        layer.weight.copy_(torch.arange(rows * columns, dtype=torch.float64).reshape(shape) / (rows * columns))
        layer.bias.fill_(0.125)
    source = import_linear(layer)
    plan = source.compile_optical()
    x = tuple(np.linspace(-1, 1, columns).tolist())
    nominal = plan.compare(x)
    assert plan.verify_basis()["passed"]
    assert plan.modes == max(shape)
    torch.testing.assert_close(torch.tensor(nominal["output"], dtype=torch.float64),
                               layer(torch.tensor(x, dtype=torch.float64)))
    perturbed = plan.compare(x, 0.05)
    assert perturbed["observed_l2_error"] <= perturbed["gain_l2_bound"] + LIMIT


def test_source_identity_snapshot_and_bias_only_reuse():
    layer = torch.nn.Linear(2, 3, dtype=torch.float32)
    before = import_linear(layer)
    old = before.computation_id
    with torch.no_grad():
        layer.bias.add_(1.0)
    assert before.computation_id == old
    assert import_linear(layer).computation_id != old
    plan = before.compile_optical()
    revised = plan.with_bias((0.5, 0.5, 0.5))
    assert revised.output_unitary is plan.output_unitary
    assert revised.input_unitary is plan.input_unitary
    assert revised.handoff()["plan_id"] != plan.handoff()["plan_id"]
    assert revised.verify_basis()["passed"]


def test_handoff_rejects_tampering_even_if_mutant_is_rehashed():
    plan = affine_example().compile_optical()
    record = json.loads(json.dumps(plan.handoff()))
    assert read_handoff(record) == plan
    record["scales"][0] += 0.2
    with pytest.raises(ValueError, match="identities"):
        read_handoff(record)
    mutant = replace(plan, scales=tuple(record["scales"]))
    with pytest.raises(ValueError, match="matrix contract"):
        read_handoff(mutant.handoff())
    assert not mutant.verify_basis()["passed"]


def test_guards():
    with pytest.raises(TypeError):
        import_linear(torch.nn.ReLU())
    layer = torch.nn.Linear(65, 1)
    with pytest.raises(ValueError, match="64"):
        import_linear(layer)
    plan = affine_example().compile_optical()
    for invalid in ((0.0,), (float("nan"), 0., 0., 0.), (1j, 0., 0., 0.)):
        with pytest.raises(ValueError):
            plan.compare(invalid)


def test_shipped_scene_binds_to_source_and_replays_on_this_host():
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "src/platform/affine-demo.json"
    document = json.loads(path.read_bytes())
    recorded = read_handoff(document["handoff"])
    assert recorded.computation.computation_id == affine_example().computation_id
    assert document["graph"] == recorded.computation.semantic_graph()
    assert document["receipt"]["passed"]
    for case in document["cases"]:
        for key in ("nominal", "perturbed"):
            expected = case[key]
            actual = recorded.compare(tuple(expected["input"]), expected["gain_error"])
            np.testing.assert_allclose(actual["output"], expected["output"], rtol=LIMIT, atol=LIMIT)
            assert [event["kind"] for event in actual["events"]] == [event["kind"] for event in expected["events"]]
