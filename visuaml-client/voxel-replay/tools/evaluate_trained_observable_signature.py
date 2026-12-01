"""Harvest exact observation signatures from trained rounded switching models."""
from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import asdict
from hashlib import sha256
from io import BytesIO
import json

import numpy as np
import torch

import evaluate_trained_motif_transfer as training
from periodic_observable_certificate import LinearCycle
from periodic_observable_signature import observable_signature, verify_signature

OUT = training.OUT.parent/"trained-observable-signature.json"
P = training.study.P


def exact_cycle(model):
    width = model.width
    with torch.inference_mode():
        transitions = (model.readout @ model.encoder).round().to(torch.int64).numpy()
        biases = (model.bias*training.SCALE).round().to(torch.int64).numpy()
    views, starts, branch_updates = [], [], []
    for phase in range(training.study.PHASES):
        k = model.branch(phase)
        matrix = np.eye(width+1, dtype=np.int64)
        matrix[:width,:width] = transitions[k]
        matrix[:width,-1] = biases[k]
        branch_updates.append(matrix % P)
        views.append(np.eye(width+1, dtype=np.int64)[:2])
        starts.append(np.eye(width+1, dtype=np.int64)[:, [0, width-1, width]])
    return LinearCycle(tuple(branch_updates),tuple(views)), tuple(starts)


def verify_rollout(oracle, system, start, seed):
    rng = np.random.default_rng(805092+seed)
    for initial_phase in (0, 5, 13):
        coefficients = np.array([rng.integers(P),rng.integers(P),1])
        state = start[initial_phase] @ coefficients % P
        actual = state[:-1].copy()
        phase = initial_phase
        for _ in range(41):
            assert np.array_equal(actual[:2], system.observations[phase] @ state % P)
            state = system.transitions[phase] @ state % P
            phase, actual = oracle.step(phase,actual)
    return 3*41


def evaluate(raw):
    archive = torch.load(BytesIO(raw),weights_only=True)
    groups = defaultdict(list)
    receipts = []
    forms = {}
    with torch.inference_mode():
        for (motif,seed), parameters in sorted(archive["models"].items()):
            model = training.LearnedNetwork(6+2*motif,seed)
            model.load_state_dict(parameters)
            model.eval()
            oracle = training.QuantizedOracle(model)
            circuit, start = exact_cycle(model)
            signature = observable_signature(circuit, start, modulus=P)
            assert verify_signature(circuit,start,signature)
            tested = verify_rollout(oracle,circuit,start,seed)
            digest = signature.digest()
            if digest in forms:
                assert forms[digest]==signature
            forms[digest] = signature
            groups[digest].append((motif,seed))
            receipts.append({"motif":motif,"seed":seed,"width":model.width,"key":digest,
                             "rounding_error_bound":oracle.bound,"live_observations":tested,
                             "native_period":len(start),"observable_period":len(signature.phases),
                             "orders":[x.dimension for x in signature.phases]})
    assert len(groups)==3
    assert all(len(members)==6 and len({x[0] for x in members})==1 for members in groups.values())
    return {"format":"visuaml-trained-observable-signature-v1", "archive_sha256":sha256(raw).hexdigest(),
            "scope":{"modulus":P,"readout_lanes":[0,1],"input_columns":["first-lane","last-lane","homogeneous-constant"],
                     "phase_anchor":0,"observation_precedes_transition":True},
            "groups":[{"key":digest,"members":members,"form":asdict(forms[digest])} for digest,members in groups.items()],
            "runs":receipts}


def format_receipt(report):
    # Keep run metadata readable and place each canonical matrix set on one line.
    metadata = {key: value for key, value in report.items() if key != "groups"}
    groups = ",\n".join("    " + json.dumps(group, separators=(",", ":")) for group in report["groups"])
    return json.dumps(metadata, indent=2)[:-2] + ',\n  "groups": [\n' + groups + "\n  ]\n}\n"


def main():
    parser=ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--write",action="store_true")
    mode.add_argument("--reload",action="store_true")
    opts=parser.parse_args()
    torch.set_num_threads(1)
    report=evaluate((training.OUT/"models.pt").read_bytes())
    if opts.write:
        OUT.write_text(format_receipt(report), encoding="utf-8", newline="\n")
    if opts.reload:
        assert json.loads(json.dumps(report))==json.loads(OUT.read_text(encoding="utf-8"))
        print("Reproduced all trained observable signatures and live rollout comparisons.")
    print(json.dumps({"groups":len(report["groups"]),"checkpoints":len(report["runs"]),
                      "live_observations":sum(row["live_observations"] for row in report["runs"])},indent=2))


if __name__=="__main__":
    main()
