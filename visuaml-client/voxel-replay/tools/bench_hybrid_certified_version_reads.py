"""Serve certified neural fields and fall back to exact versioned retrieval."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from bench_hybrid_long_version_stream import DELETED,READS_PER_WRITE,RECORDS,fixture,patch
from bench_hybrid_refinement_gate import logits
from train_hybrid_editable_memory import HybridMemory,SEEDS,episode
from visuaml.fast_weights.query_ball import hybrid_margin_lower


STREAMS = 8
CUSHION = 1e-6


def lookup(store,key,tick):
    version = store.at(f"item-{key}",tick)
    return DELETED if version.tombstone else version.payload["value"]


def certified_field(query, witness, allowed, keys, stored, state, label, temperature, alpha, scale):
    """Try each empirically exact witness, nearest first, for this one field."""
    for i in np.argsort(np.linalg.norm(witness-query,axis=1)):
        if not allowed[i]:
            continue
        nearby = witness[i]
        distance = np.linalg.norm(query-nearby)
        bound = hybrid_margin_lower(nearby,keys,stored,state,int(label),distance,
                                    temperature,alpha,scale)
        if float(bound.min()) > CUSHION:
            return True
    return False


@torch.no_grad()
def stream(model,item,initial,events,store):
    tally = Counter()
    start = perf_counter()
    anchor = model.prefill(item.keys,initial,item.chart_a)
    offset = torch.zeros_like(anchor.recurrent)
    alpha = model.attention_weight.sigmoid().item()
    scale = model.delta.output_scale.exp().item()
    temperature = model.temperature.exp().item()
    for slot,labels,noise,stale,tick in events:
        query = model.encode(item.keys.expand(len(noise),-1),noise)
        next_delta = patch(model,anchor,offset,slot,labels,query[:1],tally)
        if next_delta is None:
            anchor = model.prefill(item.keys,labels[None],item.chart_a)
            offset = torch.zeros_like(offset)
        else:
            offset = next_delta
        witnesses = torch.cat([anchor.address,query[:1]])
        verified = logits(model,anchor,witnesses,offset[0]).argmax(-1).eq(labels)
        bank = anchor.address[0].double().numpy()
        columns = anchor.facts[0].argmax(-1).numpy()
        state = (anchor.recurrent[0]+offset[0]).double().numpy()
        naive = logits(model,anchor,query[1:],offset[0]).argmax(-1)
        for j,chart in enumerate(query[1:].double().numpy()):
            served = []
            trusted = 0
            for key,q in enumerate(chart):
                tally["fields"] += 1
                if certified_field(q,witnesses[:,key].double().numpy(),verified[:,key].numpy(),
                                   bank,columns,state,int(labels[key]),temperature,alpha,scale):
                    value = int(naive[j,key])
                    tally["certified_fields"] += 1
                    trusted += 1
                    if value != int(labels[key]):
                        raise AssertionError("A certified neural field returned the wrong version.")
                else:
                    value = lookup(store,key,tick)
                    tally["retrieved_fields"] += 1
                served.append(value)
            if served != labels.tolist():
                raise AssertionError("Hybrid serving differs from the reference version.")
            tally["exact_reads"] += 1
            tally["fully_certified_reads"] += trusted == len(chart)
        tally["stale_rejected"] += stale
    tally["serving_seconds"] += perf_counter()-start
    tick = perf_counter()
    for _,labels,_,_,version in events:
        for _ in range(READS_PER_WRITE):
            result = [lookup(store,k,version) for k in range(RECORDS)]
            if result != labels.tolist():
                raise AssertionError("Lookup differs from the expected version.")
    tally["all_retrieval_seconds"] += perf_counter()-tick
    return tally


def run(path):
    torch.set_num_threads(1)
    weights = torch.load(path,map_location="cpu",weights_only=True)
    rows = []
    for seed in SEEDS:
        model = HybridMemory().eval()
        model.load_state_dict(weights[f"{seed}:cross_context"])
        rng = torch.Generator().manual_seed(seed+812749)
        counts = Counter()
        for _ in range(STREAMS):
            item = episode(rng,RECORDS,.65,batch=1)
            initial,events,store = fixture(item,rng)
            counts.update(stream(model,item,initial,events,store))
        rows.append({"seed":seed,"results":dict(counts)})
        print(seed,dict(counts),flush=True)
    return {"source_sha256":sha256(Path(__file__).read_bytes()).hexdigest(),
            "artifact_sha256":sha256(path.read_bytes()).hexdigest(),"streams_per_checkpoint":STREAMS,
            "fp_cushion":CUSHION,"rows":rows}


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("checkpoint",type=Path)
    p.add_argument("output",type=Path)
    a = p.parse_args()
    a.output.write_text(json.dumps(run(a.checkpoint),indent=2,allow_nan=False)+"\n",encoding="utf8")
