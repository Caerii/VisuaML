"""Exact deferred protection for small guarded writes in fixed hybrid charts."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from bench_composed_edit_guards import least_norm_inequalities
from bench_hybrid_refinement_gate import OBJECTIVES, READS, logits
from train_hybrid_editable_memory import HybridMemory, SEEDS, episode
from visuaml.fast_weights.operator_catalogue import CatalogueEntry, CatalogueIndex


DRAWS = 192
CAP = .65
FLOOR = .001
TOL = 1e-8
SHIFTS = (.65,1.25,1.60)


def interval(scores,label,value,read_scale):
    """Group all rival constraints into at most two scalar address bounds."""
    mask = np.arange(len(scores)) != label
    delta = read_scale*(value[label]-value[mask])
    needed = FLOOR - (scores[label]-scores[mask])
    p,n,z = delta > 0,delta < 0,delta == 0
    if np.any(needed[z] > 0):
        return None
    return (float(np.max(needed[p]/delta[p],initial=-np.inf)),
            float(np.min(needed[n]/delta[n],initial=np.inf)))


def compress(queries,scores,labels,contrast,scale):
    rows,bounds = [],[]
    target_rows = 0
    for i,(q,logits,label) in enumerate(zip(queries,scores,labels,strict=True)):
        limits = interval(logits,int(label),contrast,scale)
        if limits is None:
            return None
        low,high = limits
        if low > high:
            return None
        if np.isfinite(low):
            rows.append(q)
            bounds.append(low)
        if np.isfinite(high):
            rows.append(-q)
            bounds.append(-high)
        if i == 0:
            target_rows = len(rows)
    return np.stack(rows),np.asarray(bounds),target_rows


def inside(point,cap):
    return point is not None and np.linalg.norm(point) <= cap+TOL


def lazy(normals,bounds,target_rows,cap):
    """Protect all guard rows by adding the strongest violated row on demand."""
    active = list(range(target_rows))
    all_guards = np.arange(target_rows,len(bounds))
    # The minimum dot product over the dose ball is minus the row norm times dose.
    inspect = all_guards[bounds[all_guards] >= -cap*np.linalg.norm(normals[all_guards],axis=1)-TOL]
    solves, checked = 0,0
    while True:
        candidate = least_norm_inequalities(normals[active],bounds[active])
        solves += 1
        if not inside(candidate,cap):
            return None,solves,len(active),checked,len(inspect)
        gaps = bounds[inspect]-normals[inspect] @ candidate
        checked += len(inspect)
        if np.max(gaps,initial=0.) <= TOL:
            return candidate,solves,len(active),checked,len(inspect)
        index = int(inspect[gaps.argmax()])
        if index in active:
            raise AssertionError("A previously added guard row is violated.")
        active.append(index)


@torch.no_grad()
def measure(model,item,chart,total):
    source = model.prefill(item.keys,item.old,item.chart_a)
    q = model.encode(item.keys,chart)[0,:READS]
    previous = item.old[0,:READS]
    known = previous.clone()
    known[0] = item.replacements[0,0]
    zero = torch.zeros_like(source.recurrent[0])
    original = logits(model,source,q,zero)
    total["traces"] += 1
    if not torch.equal(original.argmax(-1),previous):
        return
    total["clean_exact"] += 1
    scale = float(model.delta.output_scale.exp()*(1-model.attention_weight.sigmoid()))
    value = np.zeros(original.shape[-1])
    value[int(known[0])],value[int(previous[0])] = 1.,-1.
    value /= np.linalg.norm(value)
    blocks = compress(q.double().numpy(),original.double().numpy(),known.numpy(),value,scale)
    if blocks is None:
        total["inconsistent_intervals"] += 1
        return
    A,b,n = blocks
    total["compiled"] += 1
    t = perf_counter()
    exhaustive = least_norm_inequalities(A,b)
    total["all_seconds"] += perf_counter()-t
    t = perf_counter()
    result,calls,active,checks,pending = lazy(A,b,n,CAP)
    total["lazy_seconds"] += perf_counter()-t
    total["full_rows"] += len(b)
    total["guard_rows"] += len(b)-n
    total["guard_rows_inside_dose"] += pending
    total["guard_rows_materialized"] += active-n
    total["iterations"] += calls
    total["guard_residual_checks"] += checks
    if inside(exhaustive,CAP) != inside(result,CAP):
        raise AssertionError("Relaxed and full solutions disagree on bounded feasibility.")
    if result is None:
        return
    total["feasible"] += 1
    total["maximum_solution_error"] = max(total["maximum_solution_error"],float(np.max(np.abs(exhaustive-result))))
    if not np.allclose(exhaustive,result,rtol=1e-6,atol=1e-7):
        raise AssertionError("Lazy planner differs from the full closest solution.")
    realized = torch.as_tensor(np.outer(result,value),dtype=zero.dtype)
    if not torch.equal(logits(model,source,q,realized).argmax(-1),known):
        raise AssertionError("Predicted strict guard feasibility disagrees with native reads.")
    total["native_joint"] += 1


def run(path):
    torch.set_num_threads(1)
    weights = torch.load(path,weights_only=True,map_location="cpu")
    totals={}
    for objective in OBJECTIVES:
        by_shift=[Counter() for _ in SHIFTS]
        for seed in SEEDS:
            model=HybridMemory().eval()
            model.load_state_dict(weights[f"{seed}:{objective}"])
            rng=torch.Generator().manual_seed(seed+448312)
            for _ in range(DRAWS):
                item=episode(rng,14,.65,batch=1)
                for delta,total in zip(SHIFTS,by_shift,strict=True):
                    chart=delta*F.normalize(torch.randn(item.chart_a.shape,generator=rng),dim=-1)
                    measure(model,item,chart,total)
        totals[objective]=[dict(x) for x in by_shift]
        print(objective,flush=True)
    h=sha256(path.read_bytes()).hexdigest()
    entries=CatalogueIndex().extend([
        CatalogueEntry.create(f"delta.deferred_guards.{name}","motif",
                              "Guard constraints are added only when the native linear read requires them",
                              tags=("recurrent_delta","guard_constraints","lazy_planning",name),
                              evidence={"artifact_sha256":h,"counts":count})
        for name,count in totals.items()
    ])
    return {"artifact_sha256":h,"source_sha256":sha256(Path(__file__).read_bytes()).hexdigest(),
            "shifts":SHIFTS,"episodes_per_checkpoint":DRAWS,"dose":CAP,"margin_floor":FLOOR,
            "totals":totals,"motif_catalogue":entries.as_dict()}


if __name__ == "__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("checkpoint",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    a.output.write_text(json.dumps(run(a.checkpoint),indent=2,allow_nan=False)+"\n",encoding="utf8")
