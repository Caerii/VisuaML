"""Measure branch-adjoint packing across trained hybrid checkpoint readouts."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from bench_hybrid_refinement_gate import OBJECTIVES
from train_hybrid_editable_memory import HybridMemory, SEEDS, episode
from visuaml.fast_weights.branch_adjoint import independent_query_rows


BRANCHES = (1,4,16,32)
REPEATS = 8


@torch.no_grad()
def setup(model, rng, batch):
    item = episode(rng,14,1.25,batch=1)
    source = model.prefill(item.keys,item.old,item.chart_a)
    charts = episode(rng,14,1.25,batch=batch).chart_b
    queries = model.encode(item.keys.expand(batch,-1),charts)[:,:3].double()
    keys = source.address[0].double()
    values = source.facts[0].double()
    a = float(model.attention_weight.sigmoid() * model.delta.output_scale.exp())
    b = float((1-model.attention_weight.sigmoid()) * model.delta.output_scale.exp())
    bank = a*((float(model.temperature.exp()) * queries @ keys.T).softmax(-1) @ values)
    return b*queries, bank, source.recurrent[0].double(), item.replacements[0,:3].tolist()


def backward(data, packed):
    queries, bias, state, labels = data
    count = len(queries)
    shape = (count,*state.shape) if packed else state.shape
    p = torch.zeros(shape,dtype=torch.float64,requires_grad=True)
    output = queries @ (state+p) + bias
    rows = []
    for i in range(count):
        path = []
        for t in range(i%3+1):
            values = output[i,t]
            alternatives = values.masked_fill(torch.arange(len(values)) == labels[t],-torch.inf)
            path.append(values[labels[t]]-alternatives.max())
        rows.append(path)
    if packed:
        return independent_query_rows(rows,p)
    flatten = [v for path in rows for v in path]
    return torch.stack([torch.autograd.grad(v,p,retain_graph=i+1<len(flatten))[0].flatten()
                        for i,v in enumerate(flatten)])


def measure(data):
    broad = backward(data,False)
    packed = backward(data,True)
    torch.testing.assert_close(broad,packed,rtol=0,atol=1e-12)
    elapsed = {"shared":[],"packed":[]}
    for i in range(REPEATS):
        for name in (("shared","packed") if i%2 == 0 else ("packed","shared")):
            tick = perf_counter()
            backward(data,name=="packed")
            elapsed[name].append(perf_counter()-tick)
    return {"shared_seconds":median(elapsed["shared"]),"packed_seconds":median(elapsed["packed"]),
            "shared_backward_calls":len(broad),"packed_backward_calls":min(len(data[0]),3),
            "max_error":float((broad-packed).abs().max())}


def run(path):
    torch.set_num_threads(1)
    weights = torch.load(path,weights_only=True,map_location="cpu")
    rows = []
    for family in OBJECTIVES:
        for seed in SEEDS:
            model=HybridMemory().eval()
            model.load_state_dict(weights[f"{seed}:{family}"])
            rng=torch.Generator().manual_seed(seed+871551)
            rows.extend({"training":family,"seed":seed,"branches":n,**measure(setup(model,rng,n))}
                        for n in BRANCHES)
    return {"source_sha256":sha256(Path(__file__).read_bytes()).hexdigest(),
            "artifact_sha256":sha256(path.read_bytes()).hexdigest(),
            "repeats":REPEATS,"torch":torch.__version__,"rows":rows}


if __name__ == "__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("checkpoint",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    a.output.write_text(json.dumps(run(a.checkpoint),indent=2,allow_nan=False)+"\n",encoding="utf8")
