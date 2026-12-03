"""Check whether batched relinearization is a cheaper verified acquisition route."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from bench_factual_acquisition import HELD, basis_of, batch_margins, joint
from bench_prospective_factual_refinement import clock
from bench_qwen_answer_free_edits import probe_batch
from bench_qwen_matched_cache_placement import greedy_batch
from qwen_attention_code_edit import Site, code_records
from qwen_attention_write_transfer import CONTEXTS, context, unchanged
from qwen_donor_free_attention import readouts
from qwen_reversible_attention import CAP, FRACTIONS, RADIUS, ROUNDS, cap_point, objective, selected_cache
from trace_qwen_memory_edit import Experiment
from visuaml.fast_weights import bounded_step

import torch


def refit(exp, base, records, case):
    """Apply an up-to-date native Jacobian, with one shared batch per line search."""
    point = np.zeros((len(records), exp.model.config.text_config.head_dim), dtype=np.float32)
    n = len(case[2][1])
    history = []
    initial = None
    for _ in range(ROUNDS):
        sampled, jac = probe_batch(exp, base, records, [case], point, True)
        sampled = sampled[0]
        if initial is None:
            initial, _ = basis_of(jac)
        residual = jac - (jac @ initial.T) @ initial
        row = {"baseline": sampled.tolist(),
               "jacobian_fraction_outside_initial_span": float(np.linalg.norm(residual) /
                                                                 max(np.linalg.norm(jac),1e-12)),
               "trials": []}
        history.append(row)
        if np.all(sampled[:n] > 0):
            result = readouts(exp, selected_cache(exp, base, records, case, point), case)
            if all(v["exact"] for v in result.values()):
                break
        step, _ = bounded_step(jac[:n],sampled[:n],jac[n:],np.minimum(sampled[n:]-.125,0.),.5,RADIUS)
        if not np.any(step):
            break
        proposals = [cap_point(point + f*step.reshape(point.shape), CAP) for f in FRACTIONS]
        forecasts = batch_margins(exp, base, records, case, proposals)
        best = []
        for i, m in enumerate(forecasts):
            safe = bool(np.all(m[n:] > 0))
            if not safe and np.all(m[n:] >= -.125):
                r = readouts(exp, selected_cache(exp, base, records, case, proposals[i]), case)
                safe = r["archive"]["exact"] and r["country"]["exact"]
            if safe and objective(m, n) < objective(sampled, n):
                best.append((objective(m,n),i))
            row["trials"].append({"fraction":FRACTIONS[i],"margins":m.tolist(),"guard_check":safe})
        if not best:
            break
        _, i = min(best)
        point = proposals[i]
        row["choice"] = i
    return point, history


def run(a):
    torch.set_num_threads(2)
    source_raw = a.original.read_bytes()
    baseline = json.loads(source_raw)
    frozen = a.footprint.read_bytes()
    layout = json.loads(frozen)
    tokenizer = sha256((a.checkpoint / "tokenizer.json").read_bytes()).hexdigest()
    expected = a.checkpoint.name, tokenizer
    if any((r["checkpoint"], r["tokenizer_sha256"]) != expected for r in (baseline,layout)):
        raise ValueError("Reference case and footprint checkpoints must match.")
    if baseline["footprint_sha256"] != sha256(frozen).hexdigest() or tuple(baseline["holdout"]) != HELD:
        raise ValueError("Comparison must preserve the frozen footprint and holdouts.")
    sites = tuple(Site(x["layer"],x["head"],x["region"],tuple(x["fields"]))
                  for x in layout["selected_before_pruning"])
    records = code_records(sites)
    exp = Experiment(a.checkpoint,a.device)
    exp.model.set_attn_implementation("eager")
    exp.model.requires_grad_(False)
    rows = []
    bridge = [row for row in baseline["rows"] if "methods" in row and row["cohort"] == "bridge"]
    fresh = [row for row in baseline["rows"] if "methods" in row and row["cohort"] == "fresh"][:2]
    for original in (*bridge,*fresh):
        fixture = original["fixture"]
        case,old = context(exp,fixture,*CONTEXTS[0][1:])
        tick = clock(exp)
        with torch.no_grad():
            base = exp.prefill(case[1][0])
        if not unchanged(readouts(exp,base,case),old):
            raise ValueError("Bridge eligibility changed.")
        point, history = refit(exp,base,records,case)
        staged = selected_cache(exp,base,records,case,point)
        candidate = {"reads":readouts(exp,staged,case)}
        elapsed = clock(exp)-tick
        active = staged if joint(candidate) else base
        held = [greedy_batch(exp,[active],exp.ids(text),case)[0] for text in HELD]
        x = {"fixture":fixture,"cohort":original["cohort"],"history":history,
             "direct":candidate,"seconds":elapsed,"holdout":held,
             "serial":{"direct":original["methods"]["serial"]["direct"],
                       "seconds":original["methods"]["serial"]["seconds"],
                       "holdout_joint":sum(joint(v) for v in original["holdout"]["serial"])}}
        rows.append(x)
        print(fixture[0], joint(candidate), round(elapsed,2), sum(joint(v) for v in held),
              f"vs serial {x['serial']['seconds']:.2f}", flush=True)
    return {"checkpoint":a.checkpoint.name,"source_sha256":sha256(Path(__file__).read_bytes()).hexdigest(),
            "reference_sha256":sha256(source_raw).hexdigest(),"holdout":HELD,"rows":rows}


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("checkpoint","footprint","original","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--device",default="cuda")
    a = p.parse_args()
    a.output.write_text(json.dumps(run(a),indent=2,allow_nan=False)+"\n",encoding="utf8")
