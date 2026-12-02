"""Compare the same protected donor-oracle edit on two native Prism 9B models."""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
from time import perf_counter

import numpy as np

from fast_weight_math import effective_queries, multi_query_edit
from fast_weight_output_solver import address_basis
from probe_bonsai_memory import Prism, prepared, row_spans
from qwen_memory_cases import RECALL_SUFFIX, TRANSFER, directional, other_code, prefix


HEAD = 4
LAYERS = (29, 20, 24)
ALTERNATE_FACT = " Its capital is"
CASES = tuple(directional(TRANSFER))[:8]
ARMS = (
    ("whole", 1, 3),
    ("ordinary", 1, 3),
    ("protected", 1, 1),
    ("protected", 1, 3),
    ("ordinary", 2, 3),
    ("protected", 2, 3),
    ("random", 2, 3),
)
SOLVE_RTOL = 1e-7


def clean_addresses(engine, full, tokens, trace_path, width):
    if not tokens:
        raise ValueError("A captured continuation must contain at least one token.")
    offset = trace_path.stat().st_size
    engine.score(full, None, tokens, (0, 0))
    rows = defaultdict(list)
    with trace_path.open("rb") as trace:
        trace.seek(offset)
        for line in trace:
            row = json.loads(line)
            match = re.fullmatch(r"q_conv_predelta[-_](\d+)", row["query_node"])
            if match is None or row["head"] != HEAD:
                raise ValueError("Prism audit layer or head mapping changed.")
            layer = int(match[1])
            if layer not in LAYERS:
                continue
            g, beta = row["g"][0], row["beta"][0]
            if row["raw_gates"]:
                g = row["a"][0]*np.logaddexp(0., g+row["dt_bias"][0])
                beta = np.exp(-np.logaddexp(0., -beta))
            key, query = (np.asarray(row[field], dtype=np.float64) for field in ("k", "q"))
            decay = np.exp(g)
            if key.shape != (width,) or query.shape != (width,) or not all(
                np.isfinite(value).all() for value in (key, query, decay, beta)
            ) or not (0 <= beta <= 1 and 0 <= decay <= 1):
                raise ValueError("Invalid captured Prism operand, gate or head width.")
            rows[layer].append((key, decay, beta, query / np.sqrt(width)))
    if set(rows) != set(LAYERS) or any(len(items) != len(tokens) for items in rows.values()):
        raise ValueError("Incomplete Prism operand capture.")
    return {
        layer: effective_queries(*(np.asarray(col) for col in zip(*record, strict=True)))
        for layer, record in rows.items()
    }


def view_matrix(state, span, stride, width):
    start = span[0]+HEAD*stride
    if stride != 4*width**2 or not (0 <= span[0] <= start < start+stride <= span[1] <= len(state)):
        raise ValueError("The selected Prism head exceeds its matrix row.")
    return np.frombuffer(state, dtype="<f4", count=width**2, offset=start).reshape(width, width).T


def assemble(recipient, donor, matrices, stride, width, targets, guards, rank, scope, kind, rng):
    result = recipient.copy()
    rows = []
    touched = []
    for layer in LAYERS[:scope]:
        span = matrices[layer]
        initial = view_matrix(recipient, span, stride, width)
        previous = view_matrix(donor, span, stride, width)
        destination = view_matrix(result, span, stride, width)
        if not np.isfinite(initial).all() or not np.isfinite(previous).all():
            raise ValueError("Native recurrent state contains nonfinite values.")
        edit = previous.astype(np.float64)-initial
        target = targets[layer][:rank]
        protected = guards[layer] if kind in ("protected", "random") else guards[layer][:0]
        basis, geometry = address_basis(target, protected, rank, rtol=SOLVE_RTOL)
        objective = target @ edit
        control_norm = None
        solve = None
        if kind != "whole":
            basis = basis[:, :geometry["edit_rank"]]
            queries = target @ basis
            coefficients, equation_rank, residual = multi_query_edit(queries, objective, rtol=SOLVE_RTOL)
            solve = {"exact": coefficients is not None, "rank": equation_rank, "irreducible_residual": residual}
            if coefficients is None:
                coefficients = np.linalg.lstsq(queries, objective, rcond=SOLVE_RTOL)[0]
            if kind == "random":
                control_norm = float(np.linalg.norm(coefficients))
                if control_norm:
                    direction = rng.normal(size=coefficients.shape)
                    coefficients = direction * (control_norm/np.linalg.norm(direction))
            edit = basis @ coefficients
        destination[:] = previous if kind == "whole" else initial+edit
        if not np.isfinite(destination).all():
            raise ValueError("The intervention could not be represented as a finite float32 Prism matrix.")
        applied = destination.astype(np.float64)-initial
        applied_norm = float(np.linalg.norm(applied))
        leakage = float(np.linalg.norm(guards[layer] @ applied))
        rounding = 16*np.finfo(np.float32).eps*max(np.linalg.norm(initial), np.linalg.norm(edit))
        if kind in ("protected", "random") and leakage > np.linalg.norm(guards[layer])*(rounding+SOLVE_RTOL*applied_norm):
            raise ValueError("A supposed protected edit leaks beyond the float32 numerical allowance.")
        if control_norm is not None and abs(applied_norm-control_norm) > rounding:
            raise ValueError("The serialized random control is not norm-matched.")
        start = span[0]+HEAD*stride
        touched.append((start, start+stride))
        rows.append({
            "layer": layer,
            "norm": applied_norm,
            "target_norm": float(np.linalg.norm(objective)),
            "target_error": float(np.linalg.norm(target @ applied-objective)),
            "guard_read_change": leakage,
            "guard_query_count": int(len(guards[layer])),
            "control_norm": control_norm,
            "basis": geometry,
            "solve": solve,
        })
    before, after = memoryview(recipient), memoryview(result)
    cursor = 0
    for start, end in sorted(touched):
        if start < cursor or before[cursor:start] != after[cursor:start]:
            raise ValueError("An intervention crossed its selected serialized head ranges.")
        cursor = end
    if before[cursor:] != after[cursor:]:
        raise ValueError("An intervention modified bytes outside the selected serialized heads.")
    return result, rows


def evaluate(engine, full, patch, suffix, alternative, recall, pair, code):
    margin, best = engine.score(full, patch, suffix, pair)
    other_margin, other_best = engine.score(full, patch, alternative, pair)
    return {
        "margin": margin, "token": best, "answer": engine.piece(best), "hit": best == pair[1],
        "paraphrase_margin": other_margin, "paraphrase_token": other_best,
        "paraphrase_answer": engine.piece(other_best), "paraphrase_hit": other_best == pair[1],
        "code": engine.recall(full, patch, recall, code),
    }


def run(engine, trace_path):
    if engine.metadata("general.architecture") != "qwen35":
        raise ValueError("The native state layout is only validated for qwen35.")
    count = engine._layers()
    interval = int(engine.metadata("qwen35.full_attention_interval"))
    layers = [i for i in range(count) if (i + 1) % interval]
    heads = int(engine.metadata("qwen35.ssm.time_step_rank"))
    width = int(engine.metadata("qwen35.ssm.state_size"))
    if heads <= HEAD or not set(LAYERS) <= set(layers):
        raise ValueError("Frozen Prism address locations do not exist in this model.")
    results = []
    rng = np.random.default_rng(8661)
    for index, case in enumerate(CASES):
        a, b, _, _, code_text = case
        payload = prepared(engine, case, other_code(code_text))
        if payload is None:
            results.append({"id": index, "case": case, "excluded": "tokenization"})
            continue
        before, incoming, fact, recall, answers, code = payload
        alternative = engine.ids(ALTERNATE_FACT)
        rec, source = prefix(a, code_text), prefix(b, other_code(code_text))
        if not alternative or any(
            engine.ids(text+ALTERNATE_FACT) != context+alternative
            for text, context in ((rec, before), (source, incoming))
        ):
            results.append({"id": index, "case": case, "excluded": "paraphrase_boundary"})
            continue
        if not code or (
            engine.ids(rec+RECALL_SUFFIX+" "+code_text) != before+recall+code
            or engine.ids(source+RECALL_SUFFIX) != incoming+recall
        ):
            results.append({"id": index, "case": case, "excluded": "recall_boundary"})
            continue
        full, partial = engine.prefill(before)
        donor_full, donor = engine.prefill(incoming)
        _, spans, stride = row_spans(partial, layers, count, heads, width)
        _, donor_spans, donor_stride = row_spans(donor, layers, count, heads, width)
        if (spans, stride) != (donor_spans, donor_stride):
            raise ValueError("Prism donor and recipient layouts differ.")
        clean = evaluate(engine, full, None, fact, alternative, recall, answers, code)
        identity = evaluate(engine, full, partial, fact, alternative, recall, answers, code)
        if clean != identity:
            raise ValueError("Unchanged partial state altered native output.")
        intact_donor = evaluate(engine, donor_full, None, fact, alternative, recall, answers, code)
        if clean["token"] != answers[0] or not clean["code"]["exact"]:
            results.append({"id": index, "case": case, "excluded": "clean_behavior", "clean": clean,
                            "intact_donor": intact_donor})
            continue
        f = clean_addresses(engine, full, fact, trace_path, width)
        g = clean_addresses(engine, full, recall + code[:-1], trace_path, width)
        alt = clean_addresses(engine, full, alternative, trace_path, width)
        target = {layer: np.stack([f[layer][-1], alt[layer][-1]]) for layer in LAYERS}
        arms = {}
        for kind, rank, scope in ARMS:
            start = perf_counter()
            state, metrics = assemble(partial, donor, spans, stride, width, target, g, rank, scope, kind, rng)
            arm = evaluate(engine, full, state, fact, alternative, recall, answers, code)
            arms[f"{kind}:{rank}:{scope}"] = {**arm, "math": metrics, "wall_seconds": perf_counter() - start}
        for random, edited in zip(arms["random:2:3"]["math"], arms["protected:2:3"]["math"], strict=True):
            if random["layer"] != edited["layer"] or not np.isclose(random["norm"], edited["norm"], rtol=1e-5, atol=1e-6):
                raise ValueError("Protected and random perturbations differ in serialized norm.")
        results.append({"id": index, "case": case, "clean": clean, "identity": identity,
                        "intact_donor": intact_donor, "arms": arms})
        print("Prism protected", index, flush=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bridge", "runtime", "checkpoint", "output"):
        parser.add_argument(name, type=lambda path: Path(path).resolve())
    args = parser.parse_args()
    raw = args.output.with_suffix(".jsonl")
    if args.output.suffix != ".json" or raw.exists() or args.output.exists():
        parser.error("Choose a new .json output and associated .jsonl native trace.")
    if not args.output.parent.is_dir():
        parser.error("The output directory must exist.")
    env_key = "VISUAML_PRISM_GDN_CAPTURE"
    previous_capture = os.environ.get(env_key)
    os.environ[env_key] = str(raw)
    try:
        engine = Prism(args.bridge, args.runtime, args.checkpoint)
        try:
            rows = run(engine, raw)
            version = engine.version.strip()
        finally:
            engine.close()
    finally:
        if previous_capture is None:
            os.environ.pop(env_key, None)
        else:
            os.environ[env_key] = previous_capture
    trace_hash = None
    if raw.exists():
        with raw.open("rb") as stream:
            trace_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    receipt = {"checkpoint": args.checkpoint.name, "runtime": version,
               "head": HEAD, "layers": LAYERS, "trace_sha256": trace_hash,
               "trace_bytes": raw.stat().st_size if raw.exists() else 0,
               "checkpoint_bytes": args.checkpoint.stat().st_size, "rows": rows}
    args.output.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf8")
