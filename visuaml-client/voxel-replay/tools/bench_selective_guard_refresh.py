"""Reuse old-answer sensitivities while refreshing the target directions."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from bench_factual_acquisition import HELD, FIELDS, batch_margins, joint
from bench_prospective_factual_refinement import clock
from bench_qwen_matched_cache_placement import greedy_batch
from qwen_attention_code_edit import Site, code_records
from qwen_attention_write_transfer import CONTEXTS, context, unchanged
from qwen_donor_free_attention import readouts, synthesis_cache
from qwen_donor_free_memory import clone_graph, margin
from qwen_reversible_attention import CAP, FRACTIONS, RADIUS, ROUNDS, cap_point, objective, selected_cache
from trace_qwen_memory_edit import Experiment
from visuaml.fast_weights import bounded_step


MODES = ("full_refresh", "selective_refresh")
GUARD_RESERVE = .375


def differentiated_rows(exp, base, records, case, point, full):
    """Only the requested queries and backward rows enter the graph."""
    targets = (case[2][1], case[2][0], case[3])
    conditions = list(zip(case[4], targets, strict=True))
    if not full:
        conditions = conditions[:1]
    suffixes = [q+y[:-1] for q,y in conditions]
    width = max(map(len,suffixes))
    sequence = torch.zeros((len(conditions),width),dtype=torch.long,device=exp.device)
    for i,seq in enumerate(suffixes):
        sequence[i,:len(seq)] = torch.as_tensor(seq,device=exp.device)
    delta = torch.tensor(point,device=exp.device,requires_grad=True)
    cache = synthesis_cache(base,records,case[-1],delta)
    if full:
        for layer in cache.layers:
            for name in FIELDS:
                x = getattr(layer,name,None)
                if x is not None:
                    setattr(layer,name,x.repeat((len(conditions),)+(1,)*(x.ndim-1)))
    progress = [[] for _ in conditions]
    for t in range(width):
        out = exp.step(sequence[:,t:t+1],cache)
        cache = clone_graph(out.past_key_values)
        for i,(q,y) in enumerate(conditions):
            j = t-len(q)+1
            if 0 <= j < len(y):
                progress[i].append(margin(out.logits[i:i+1],y[j],soft=(i == 0))[0])
    scores = torch.stack([v for path in progress for v in path])
    jac = torch.stack([torch.autograd.grad(value,delta,retain_graph=i+1 < len(scores))[0].flatten()
                       for i,value in enumerate(scores)])
    return scores.detach().cpu().numpy(),jac.cpu().numpy()


def select(exp, base, records, case, n, point, step, baseline):
    candidates = [cap_point(point+fraction*step.reshape(point.shape),CAP) for fraction in FRACTIONS]
    margins = batch_margins(exp,base,records,case,candidates)
    rows, accepted = [], []
    for i,scores in enumerate(margins):
        ok = bool(np.all(scores[n:] > 0))
        if not ok and np.all(scores[n:] >= -.125):
            reads = readouts(exp,selected_cache(exp,base,records,case,candidates[i]),case)
            ok = all(reads[x]["exact"] for x in ("archive","country"))
        value = objective(scores,n)
        if ok and value < objective(baseline,n):
            accepted.append((value,i))
        rows.append({"fraction":FRACTIONS[i],"scores":scores.tolist(),"guard":ok})
    if not accepted:
        return None, None, rows
    _,i = min(accepted)
    return candidates[i], margins[i], rows


def fit(exp, base, records, case, mode):
    point = np.zeros((len(records),exp.model.config.text_config.head_dim),dtype=np.float32)
    n = len(case[2][1])
    guards, scores = None,None
    trace = []
    costs = {"backward_rows":0,"full_refreshes":0,"target_only_refreshes":0,
             "differentiation_seconds":0.,"line_search_seconds":0.}
    for _ in range(ROUNDS):
        if scores is not None and np.all(scores[:n] >= 0):
            reads = readouts(exp,selected_cache(exp,base,records,case,point),case)
            if all(v["exact"] for v in reads.values()):
                break
        full = (mode == "full_refresh" or guards is None or min(scores[n:]) < GUARD_RESERVE)
        latest = {}
        for refresh in ((True,) if full else (False,True)):
            tick = clock(exp)
            measured,jac = differentiated_rows(exp,base,records,case,point,refresh)
            costs["differentiation_seconds"] += clock(exp)-tick
            costs["backward_rows"] += len(measured)
            costs["full_refreshes" if refresh else "target_only_refreshes"] += 1
            if refresh:
                if guards is not None:
                    latest["guard_jacobian_relative_change"] = float(
                        np.linalg.norm(jac[n:]-guards)/max(np.linalg.norm(guards),1e-12))
                guards = jac[n:]
                scores = measured
            else:
                scores = np.concatenate((measured,scores[n:]))
            step,residual = bounded_step(jac[:n],scores[:n],guards,np.minimum(scores[n:]-.125,0.),.5,RADIUS)
            tick = clock(exp)
            proposal, native, trials = select(exp,base,records,case,n,point,step,scores)
            costs["line_search_seconds"] += clock(exp)-tick
            trace.append({"full":refresh,"scores":scores.tolist(),"residual":residual,
                          "trials":trials,"moved":proposal is not None,**latest})
            if proposal is not None:
                point,scores = proposal,native
                break
        if proposal is None:
            break
    return point, {**costs,"trace":trace}


def trial(exp, records, case, mode):
    tick = clock(exp)
    with torch.no_grad():
        base = exp.prefill(case[1][0])
    point, data = fit(exp,base,records,case,mode)
    stage = selected_cache(exp,base,records,case,point)
    direct = {"reads":readouts(exp,stage,case),"serial":True}
    elapsed = clock(exp)-tick
    active = stage if joint(direct) else base
    held = [greedy_batch(exp,[active],exp.ids(text),case)[0] for text in HELD]
    return {**data,"seconds":elapsed,"direct":direct,"holdout":held}


def run(a):
    torch.set_num_threads(2)
    raw = a.reference.read_bytes()
    previous = json.loads(raw)
    frozen = a.footprint.read_bytes()
    layout = json.loads(frozen)
    tokenizer = sha256((a.checkpoint / "tokenizer.json").read_bytes()).hexdigest()
    if (layout["checkpoint"],layout["tokenizer_sha256"]) != (a.checkpoint.name,tokenizer):
        raise ValueError("Frozen layout uses a different checkpoint or tokenizer.")
    if previous["footprint_sha256"] != sha256(frozen).hexdigest() or tuple(previous["holdout"]) != HELD:
        raise ValueError("Reference case footprint and holdouts must match.")
    sites = tuple(Site(x["layer"],x["head"],x["region"],tuple(x["fields"]))
                  for x in layout["selected_before_pruning"])
    records = code_records(sites)
    exp = Experiment(a.checkpoint,a.device)
    exp.model.set_attn_implementation("eager")
    exp.model.requires_grad_(False)
    rows = []
    for i,row in enumerate(x for x in previous["rows"] if "methods" in x):
        case,old = context(exp,row["fixture"],*CONTEXTS[0][1:])
        with torch.no_grad():
            base = exp.prefill(case[1][0])
        if not unchanged(readouts(exp,base,case),old):
            raise ValueError("Previously eligible reference became ineligible.")
        result = {}
        for mode in MODES if i%2 == 0 else reversed(MODES):
            result[mode] = trial(exp,records,case,mode)
            print(row["fixture"][0],mode,joint(result[mode]["direct"]),
                  round(result[mode]["seconds"],2),result[mode]["backward_rows"],
                  sum(joint(x) for x in result[mode]["holdout"]),flush=True)
        rows.append({"fixture":row["fixture"],"modes":result})
    return {"checkpoint":a.checkpoint.name,"source_sha256":sha256(Path(__file__).read_bytes()).hexdigest(),
            "reference_sha256":sha256(raw).hexdigest(),"guard_reserve":GUARD_RESERVE,
            "holdout":HELD,"rows":rows}


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for field in ("checkpoint","footprint","reference","output"):
        p.add_argument(field,type=Path)
    p.add_argument("--device",default="cuda")
    a = p.parse_args()
    a.output.write_text(json.dumps(run(a),indent=2,allow_nan=False)+"\n",encoding="utf8")
