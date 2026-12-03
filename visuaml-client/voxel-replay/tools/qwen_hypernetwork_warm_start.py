"""Compare learned low-rank cache proposals on held-out teaching entities."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from qwen_attention_code_edit import Site, code_records
from qwen_attention_write_transfer import context
from qwen_donor_free_attention import measure, readouts
from qwen_key_value_factorial import BLANK
from qwen_memory_object import Request, authorized_patch, compile_objects
from qwen_reversible_attention import CAP, cap_point, norm, search, selected_cache
from qwen_typed_attention_transfer import CacheSession, cache_rows
from trace_qwen_memory_edit import Experiment
from visuaml.fast_weights.snapshots import decode_snapshot


def features(exp, state, ids):
    """Use the recipient record summary and a frozen embedding of the desired code."""
    with torch.no_grad():
        words = exp.model.get_input_embeddings()(torch.tensor(ids, device=exp.device)).float().cpu().numpy()
    compressed = words.reshape(len(ids), 8, -1).mean(axis=-1).ravel()
    statistics = np.stack((state.mean(axis=1), np.abs(state).mean(axis=1),
                           np.sqrt(np.mean(state**2, axis=1))), axis=-1)
    return np.concatenate((statistics.ravel(), compressed)).astype(np.float32)


def fit(inputs, offsets):
    """Learn coefficients of the teacher edit subspace, with a mean-only comparator."""
    shape = offsets[0].shape
    samples = np.stack(offsets).reshape(len(offsets), -1)
    center = samples.mean(axis=0)
    _, values, basis = np.linalg.svd(samples - center, full_matrices=False)
    rank = min(4, int(np.count_nonzero(values > values[0] * 1e-5)))
    if rank == 0:
        raise ValueError("Two distinct verified edits are required for a learned deviation.")
    directions = basis[:rank]
    coefficients = (samples - center) @ directions.T
    x = np.stack(inputs)
    mean, scale = x.mean(axis=0), np.maximum(x.std(axis=0), .01)
    y = torch.from_numpy(coefficients.astype(np.float32))
    x = torch.from_numpy(np.clip((x - mean) / scale, -3., 3.).astype(np.float32))
    torch.manual_seed(116220)
    proposer = nn.Sequential(nn.Linear(x.shape[1], 16), nn.Tanh(), nn.Linear(16, rank))
    optimizer = torch.optim.AdamW(proposer.parameters(), lr=.02)
    for _ in range(120):
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.mse_loss(proposer(x), y)
        loss.backward()
        optimizer.step()

    def predict(new):
        x_new = torch.from_numpy(np.clip((new - mean) / scale, -3., 3.).astype(np.float32))
        with torch.no_grad():
            weights = proposer(x_new).numpy()
        return cap_point((center + weights @ directions).reshape(shape), CAP)

    return predict, cap_point(center.reshape(shape), CAP), rank


def read_teacher(args, exp, row):
    label = row["teacher"]
    data = (args.teachers / f"{row['subject'].lower()}-{row['context']}.vms").read_bytes()
    if sha256(data).hexdigest() != label["sha256"]:
        raise ValueError("Teacher snapshot changed.")
    arrays, _ = decode_snapshot(data, checkpoint_id=exp.checkpoint_id,
                                tokenizer_id=label["prefix_binding"], request_version=1)
    if bool(arrays["joint_verified"][0]) != label["success"]:
        raise ValueError("Teacher verification flag changed.")
    return arrays


def refine(exp, base, records, case, proposal, safe_start):
    def probe(values):
        scores, _ = measure(exp, base, records, case, values, False)
        safe = bool(np.all(scores[2:] >= 0))
        if safe and np.any(scores[2:] == 0):
            reads = readouts(exp, selected_cache(exp, base, records, case, values), case)
            safe = all(reads[key]["exact"] for key in ("archive", "country"))
        return scores, safe

    def jacobian(values):
        return measure(exp, base, records, case, values, True)[1]

    initial = proposal if safe_start else np.zeros_like(proposal)
    return search(initial, probe, jacobian)


def run(args):
    torch.set_num_threads(2)
    report = json.loads(args.factorial.read_bytes())
    raw = args.footprint.read_bytes()
    f = json.loads(raw)
    if report["footprint_sha256"] != sha256(raw).hexdigest():
        raise ValueError("Training and test footprints differ.")
    tokenizer = sha256((args.checkpoint / "tokenizer.json").read_bytes()).hexdigest()
    if (args.checkpoint.name, tokenizer) != (report["checkpoint"], report["tokenizer_sha256"]):
        raise ValueError("Training and test checkpoints differ.")
    sites = tuple(Site(v["layer"], v["head"], v["region"], tuple(v["fields"])) for v in f["selected_before_pruning"])
    records = code_records(sites)
    exp = Experiment(args.checkpoint, args.device)
    exp.checkpoint_id = args.checkpoint.name
    exp.model.requires_grad_(False)
    objects = {obj.entity: obj for obj in compile_objects(args.footprint, args.teaching, args.sweep, args.factorial)}
    sweep = json.loads(args.sweep.read_bytes())
    desired = {r["subject"]: r["requested"] for r in sweep["rows"] if r.get("committed")}
    definitions = {label: (header, archive, extra) for items in report["cohort_definitions"].values()
                   for label, header, archive, extra in items}
    eligible = [row for row in report["rows"] if "teacher" in row]
    confirmation = []
    if args.confirm:
        confirm = json.loads(args.confirm.read_bytes())
        if (confirm["checkpoint"], confirm["tokenizer_sha256"]) != (exp.checkpoint_id, tokenizer):
            raise ValueError("The separate prospective cohort belongs to another model.")
        for row in confirm["rows"]:
            if "semantic" not in row:
                continue
            label = f"confirm_{row['candidate']}"
            definitions[label] = tuple(confirm["screen"][row["candidate"]])
            confirmation.append({"subject": row["entity"], "context": label, "cohort": "prospective_confirm",
                                 "prefix": row["prefix"], "teacher": {"success": row["semantic"]["committed"]},
                                 "linking_total_online_seconds": row["semantic"]["total_seconds"],
                                 "arms": {"rebuild": row["rebuild"]}})
    result = []
    for held in sorted({r["subject"] for r in report["rows"]}):
        train_all = [r for r in eligible if r["subject"] != held]
        train = [r for r in train_all if r["teacher"]["success"]]
        test = [r for r in eligible + confirmation if r["subject"] == held]
        fold = {"held_out_entity": held, "training_entities": sorted({r["subject"] for r in train_all}),
                "verified_training_examples": len(train), "held_out_eligible": len(test), "rows": []}
        result.append(fold)
        if len(train) < 2 or not test:
            fold["excluded"] = "insufficient_verified_training_or_test"
            continue
        fold["teacher_seconds"] = sum(r["linking_total_online_seconds"] for r in train_all)
        start = perf_counter()
        examples = [read_teacher(args, exp, r) for r in train]
        predict, mean, rank = fit([features(exp, r["recipient"], r["target_ids"]) for r in examples],
                                  [r["delta"] for r in examples])
        fold["fit_seconds"] = perf_counter() - start
        fold["learned_rank"] = rank
        for row in test:
            header, archive, distractor = definitions[row["context"]]
            case, _ = context(exp, (held, archive, BLANK, desired[held]), header, distractor)
            if case[0][0] != row["prefix"]:
                raise ValueError("Held-out fixture drifted.")
            with torch.no_grad():
                base = exp.prefill(case[1][0])
                state = np.stack([x.float().cpu().numpy() for x in cache_rows(base, records, case[-1])])
            memory = objects[held]
            request = Request(held, memory.field, memory.revision, exp.checkpoint_id, tokenizer,
                              report["footprint_sha256"], case[0][0], tuple(case[1][0]),
                              tuple(exp.ids(" " + BLANK)), case)

            def guarded(values):
                session = CacheSession(exp, base, records, case, exp.checkpoint_id)
                return session.apply(authorized_patch(memory, request, session.target, values))

            start = perf_counter()
            proposal = predict(features(exp, state, case[2][1]))
            direct = guarded(proposal)
            direct["total_seconds"] = perf_counter() - start
            central = guarded(mean)
            acceptable = all(direct.get("reads", {}).get(k, {}).get("exact", False) for k in ("archive", "country"))
            if direct["committed"]:
                warm = {**direct, "refined": False, "started_from_proposal": True}
            else:
                start = perf_counter()
                improved, _, trace = refine(exp, base, records, case, proposal, acceptable)
                warm = guarded(improved)
                warm.update(total_seconds=direct["total_seconds"] + perf_counter() - start,
                            trace=trace, refined=True, started_from_proposal=acceptable)
            fold["rows"].append({"context": row["context"], "cohort": row["cohort"], "proposal_norm": norm(proposal),
                                 "memory_object_id": memory.object_id,
                                 "direct": direct, "warm_start": warm, "mean_only": central,
                                 "scratch": {"committed": row["teacher"]["success"],
                                             "seconds": row["linking_total_online_seconds"]},
                                 "fixed": row["arms"].get("matched_fixed"),
                                 "rebuild": row["arms"]["rebuild"]})
            print(held, row["context"], direct["committed"], warm["committed"], flush=True)
    return {"checkpoint": exp.checkpoint_id, "split": "leave_one_entity_out", "folds": result}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("checkpoint", "footprint", "sweep", "factorial", "teachers", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--teaching", type=Path, default=Path("evidence/local-w-typed-attention-transfer.json"))
    parser.add_argument("--confirm", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8")
