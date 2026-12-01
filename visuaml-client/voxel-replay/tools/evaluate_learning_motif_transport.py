"""Measure whether function-preserving rewrites preserve how a motif learns."""
from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
import json

import numpy as np
import torch

import evaluate_trained_motif_transfer as trained

OUT = trained.OUT.parent / "learning-motif-transport.json"
STEPS = 16
KINDS = ("orthogonal", "scale", "anisotropic")
ARMS = ("native", "ordinary", "scalar", "transport")


def change_of_basis(width, kind, rng):
    q, _ = torch.linalg.qr(torch.from_numpy(rng.normal(size=(width, width))))
    if kind == "orthogonal":
        return q
    if kind == "scale":
        return 3*q
    return (q*torch.linspace(1/3, 3, width, dtype=q.dtype)) @ q.T


def train_case(enc, dec, gauge, inputs, target, heldout, held_target):
    inverse = torch.linalg.inv(gauge)
    lifted_enc, lifted_dec = gauge @ enc, dec @ inverse
    enc_metric = gauge @ gauge.T
    dec_metric = inverse.T @ inverse
    reference = dec @ enc
    assert torch.allclose(lifted_dec @ lifted_enc, reference, atol=1e-12, rtol=1e-12)
    output_grad = (inputs @ reference.T-target).T @ inputs / len(inputs)
    weight_response = dec @ dec.T @ output_grad + output_grad @ enc.T @ enc
    lifted_response = lifted_dec @ lifted_dec.T @ output_grad + output_grad @ lifted_enc.T @ lifted_enc
    scale = float((lifted_response*weight_response).sum()/(lifted_response.square().sum()))
    assert scale > 0
    # Allow the same stable learning-rate cap for every arm. Give scalar
    # calibration the best one-step tangent match in Frobenius distance.
    displacement_bound = max(
        float(torch.linalg.norm(dec, ord=2)**2+torch.linalg.norm(enc, ord=2)**2),
        float(torch.linalg.norm(lifted_dec, ord=2)**2+torch.linalg.norm(lifted_enc, ord=2)**2)*max(scale, 1.),
    )
    eta = .6 / (displacement_bound*float(torch.linalg.norm(inputs, ord=2)**2)/len(inputs))
    curves = {}
    traces = {}
    for arm in ARMS:
        source_enc, source_dec = (enc, dec) if arm == "native" else (lifted_enc, lifted_dec)
        left = source_enc.clone().requires_grad_()
        right = source_dec.clone().requires_grad_()
        readout = []
        train, test = [], []
        for step in range(STEPS+1):
            output = inputs @ left.T @ right.T
            loss = (output-target).square().sum()/(2*len(inputs))
            train.append(float(loss.detach()))
            with torch.no_grad():
                unseen = heldout @ left.T @ right.T
                test.append(float((unseen-held_target).square().mean()))
                readout.append((left.detach().clone(), right.detach().clone(), unseen))
            if step == STEPS:
                break
            left_grad, right_grad = torch.autograd.grad(loss, (left, right))
            with torch.no_grad():
                if arm == "transport":
                    left_grad = enc_metric @ left_grad
                    right_grad = right_grad @ dec_metric
                if arm == "scalar":
                    left_grad = scale*left_grad
                    right_grad = scale*right_grad
                left -= eta*left_grad
                right -= eta*right_grad
        curves[arm] = {"train": train, "heldout": test}
        traces[arm] = readout
    source = traces["native"]
    transported = traces["transport"]
    max_factor_error = max(float(max((le-gauge @ a).abs().max(), (ri-b @ inverse).abs().max()))
                           for (a, b, _), (le, ri, _) in zip(source, transported, strict=True))
    assert max_factor_error < 1e-11
    for arm in ARMS:
        errors = [float((a[2]-b[2]).abs().max()) for a, b in zip(source, traces[arm], strict=True)]
        curves[arm]["max_heldout_effect_gap"] = max(errors)
    assert curves["transport"]["max_heldout_effect_gap"] < 1e-11
    norm = torch.linalg.norm(weight_response)
    assert norm > 0
    return {"gauge_condition": float(torch.linalg.cond(gauge)), "learning_rate": eta,
            "optimal_scalar_initial": scale,
            "ordinary_initial_tangent_gap": float(torch.linalg.norm(weight_response-lifted_response)/norm),
            "scalar_initial_tangent_gap": float(torch.linalg.norm(weight_response-scale*lifted_response)/norm),
            "transport_max_factor_gap": max_factor_error, "arms": curves}


def attention_outputs(parameters, inputs):
    query, key, value, output = parameters
    logits = (inputs @ query.T) @ (inputs @ key.T).transpose(-1, -2)
    weights = (logits/query.shape[0]**.5).softmax(dim=-1)
    return weights @ (inputs @ value.T) @ output.T


def evaluate_attention(archive):
    cases = []
    for (motif, seed), state in sorted(archive["models"].items()):
        value, output = state["encoder"][0], state["readout"][0]
        width = len(value)
        rng = np.random.default_rng(19603+seed+motif*1000)
        query, key = torch.from_numpy(rng.normal(size=(2, width, width)))/width**.5
        source = (query, key, value, output)
        gauge = change_of_basis(width, "anisotropic", rng)
        inverse = torch.linalg.inv(gauge)
        moved = (query, key, gauge @ value, output @ inverse)
        training = torch.from_numpy(rng.normal(size=(5, 5, width)))
        heldout = torch.from_numpy(rng.normal(size=(4, 9, width)))
        target_parameters = tuple(weight+torch.from_numpy(rng.normal(size=weight.shape))*(.12/width**.5)
                                  for weight in source)
        targets = attention_outputs(target_parameters, training)
        held_targets = attention_outputs(target_parameters, heldout)
        traces = {}
        for arm in ("native", "ordinary", "transport"):
            parameters = tuple(weight.clone().requires_grad_() for weight in (source if arm == "native" else moved))
            trajectory = []
            for step in range(STEPS+1):
                prediction = attention_outputs(parameters, training)
                loss = (prediction-targets).square().sum()/(2*len(training)*training.shape[1])
                with torch.no_grad():
                    test = attention_outputs(parameters, heldout)
                    trajectory.append((test, tuple(weight.detach().clone() for weight in parameters), float(loss)))
                if step == STEPS:
                    break
                dq, dk, dv, do = torch.autograd.grad(loss, parameters)
                if arm == "transport":
                    dv, do = (gauge @ gauge.T) @ dv, do @ (inverse.T @ inverse)
                with torch.no_grad():
                    for weight, derivative in zip(parameters, (dq, dk, dv, do), strict=True):
                        weight -= .035*derivative
            traces[arm] = trajectory
        def divergence(arm):
            return max(float((old[0]-new[0]).abs().max())
                       for old, new in zip(traces["native"], traces[arm], strict=True))
        assert divergence("transport") < 1e-11
        source_final = traces["native"][-1][1]
        target_final = traces["transport"][-1][1]
        query_key_gap = max(float((x-y).abs().max()) for x, y in zip(source_final[:2], target_final[:2], strict=True))
        query_key_movement = sum(float((x-y).norm()) for x, y in zip(source[:2], source_final[:2], strict=True))
        assert query_key_gap < 1e-11 and query_key_movement > .001
        cases.append({"motif": motif, "seed": seed, "width": width, "heldout_length": heldout.shape[1],
                      "ordinary_gap": divergence("ordinary"), "transport_gap": divergence("transport"),
                      "query_key_gap": query_key_gap, "query_key_movement": query_key_movement,
                      "arms": {arm: {"train_loss": [step[2] for step in trace],
                                     "heldout_loss": [float((step[0]-held_targets).square().mean()) for step in trace]}
                               for arm, trace in traces.items()}})
    assert all(case["ordinary_gap"] > .001 for case in cases)
    return {"cases": cases, "ordinary_median_gap": float(np.median([row["ordinary_gap"] for row in cases])),
            "transport_max_gap": max(row["transport_gap"] for row in cases)}


def evaluate(archive):
    cases = []
    for (motif, seed), state in sorted(archive["models"].items()):
        for branch in range(2):
            enc, dec = state["encoder"][branch], state["readout"][branch]
            width = enc.shape[0]
            rng = np.random.default_rng(71351+seed+motif*1009+branch)
            inputs = torch.from_numpy(rng.normal(size=(2*width, width)))
            heldout = torch.from_numpy(rng.normal(size=(3*width, width)))
            # The learning task changes the effective local map in a fresh
            # direction. Both arms see identical examples and initialization.
            change = torch.from_numpy(rng.normal(size=(width, width)))*(.15/width**.5)
            goal = dec @ enc+change
            gauges_rng = np.random.default_rng(89207+seed*3+branch)
            for kind in KINDS:
                gauge = change_of_basis(width, kind, gauges_rng)
                result = train_case(enc, dec, gauge, inputs, inputs @ goal.T, heldout, heldout @ goal.T)
                cases.append(dict(result, motif=motif, seed=seed, branch=branch, width=width, kind=kind))
    summary = {}
    for kind in KINDS:
        matching = [r for r in cases if r["kind"] == kind]
        summary[kind] = {
            "cases": len(matching),
            "median_tangent_gap": {
                arm: float(np.median([r[f"{arm}_initial_tangent_gap"] for r in matching]))
                for arm in ("ordinary", "scalar")
            },
            "max_factor_gap_under_transport": max(r["transport_max_factor_gap"] for r in matching),
            "median_max_heldout_effect_gap": {
                arm: float(np.median([r["arms"][arm]["max_heldout_effect_gap"] for r in matching])) for arm in ARMS
            },
            "median_final_heldout_loss": {
                arm: float(np.median([r["arms"][arm]["heldout"][-1] for r in matching])) for arm in ARMS
            },
        }
    assert summary["orthogonal"]["median_max_heldout_effect_gap"]["ordinary"] < 1e-11
    assert summary["anisotropic"]["median_tangent_gap"]["scalar"] > .1
    return {"format": "visuaml-learning-motif-transport-v1", "cases": cases, "summary": summary,
            "attention": evaluate_attention(archive)}


def main():
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    artifact = (trained.OUT / "models.pt").read_bytes()
    document = evaluate(torch.load(BytesIO(artifact), weights_only=True))
    document["archive_sha256"] = sha256(artifact).hexdigest()
    document["steps"] = STEPS
    if args.write:
        header = json.dumps({key: value for key, value in document.items() if key != "cases"}, indent=2)
        cases = ",\n".join(json.dumps(case) for case in document["cases"])
        OUT.write_text(header[:-2]+',\n  "cases": [\n'+cases+'\n  ]\n}\n', encoding="utf-8", newline="\n")
    if args.reload:
        assert document == json.loads(OUT.read_text(encoding="utf-8"))
        print(f"Reproduced {len(document['cases'])} expert traces and {len(document['attention']['cases'])} attention traces.")
    print(json.dumps(document["summary"], indent=2))
    print(json.dumps({key: value for key, value in document["attention"].items() if key != "cases"}, indent=2))


if __name__ == "__main__":
    main()
