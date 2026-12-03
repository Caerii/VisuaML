"""Compare verified writes, selective rebuild, and retrieval on longer versioned streams."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

from bench_hybrid_memory_lifecycle import DELETED,current,set_value
from bench_hybrid_refinement_gate import OBJECTIVES,logits
from train_hybrid_editable_memory import DOSES,SEEDS,HybridMemory,State,episode
from visuaml.fast_weights.operator_catalogue import CatalogueEntry,CatalogueIndex
from visuaml.fast_weights.version_index import SnapshotStore


STREAMS = 24
WRITES = 18
READS_PER_WRITE = 3
RECORDS = 14
TOUCHED = 5
POLICIES = ("patch","repair_rebuild","rebuild","retrieval")


def fixture(item,g):
    initial = item.old % DELETED
    store = SnapshotStore()
    for i,value in enumerate(initial[0].tolist()):
        store.commit(f"item-{i}",{"value":value})
    rows = []
    for t in range(WRITES):
        # Cycle through new records, then revisit them and occasionally delete/reinsert.
        slot = t % TOUCHED
        version = store.at(f"item-{slot}",store.tick).revision
        old = int(current(store,RECORDS)[0,slot])
        desired = DELETED if t % 6 == 5 else (old+1+t) % DELETED
        if desired == old:
            desired = (desired+1) % DELETED
        if not set_value(store,slot,version,desired):
            raise AssertionError("A current write was rejected.")
        want = current(store,RECORDS)[0]
        if t%3 == 1:
            before = store.head_digest
            if set_value(store,slot,version,initial[0,slot].item()) or before != store.head_digest:
                raise AssertionError("A stale write changed the external record.")
        noise = F.normalize(torch.randn(READS_PER_WRITE+1,RECORDS,item.chart_a.shape[-1],generator=g),dim=-1)
        magnitudes = torch.tensor([.95,.65,1.25,1.60])[:,None,None]
        rows.append((slot,want,noise*magnitudes,t%3 == 1,store.tick))
    return initial,rows,store


def patch(model,source,offset,slot,wanted,calibration,counts):
    order = [slot]+[i for i in range(RECORDS) if i != slot]
    edit_source = State(source.address[:,order],source.facts[:,order],source.recurrent+offset)
    cal = torch.cat((source.address,calibration))
    for dose in DOSES:
        delta = model.edit(edit_source,wanted[None,order],1,dose)
        candidate = offset+delta
        native = logits(model,source,cal,candidate[0]).argmax(-1)
        counts["candidate_doses"] += 1
        counts["verification_reads"] += len(cal)*RECORDS
        if bool(native.eq(wanted).all()):
            return candidate
    return None


@torch.no_grad()
def read_stream(model,item,initial,events,store,policy):
    counts = Counter()
    start = perf_counter()
    if policy != "retrieval":
        anchor = model.prefill(item.keys,initial,item.chart_a)
        offset = torch.zeros_like(anchor.recurrent)
        counts["prefills"] = 1
    for i,(slot,wanted,noise,rejected,version_tick) in enumerate(events):
        action = "retrieval"
        counts["accepted_writes"] += 1
        counts["stale_rejected"] += rejected
        if policy == "retrieval":
            # Resolve the exact recorded snapshot; no model cache is retained.
            reads = []
            for _ in range(READS_PER_WRITE):
                records = [store.at(f"item-{key}", version_tick) for key in range(RECORDS)]
                reads.append([DELETED if record.tombstone else record.payload["value"]
                              for record in records])
            result = torch.tensor(reads)
        else:
            readers = model.encode(item.keys.expand(len(noise),-1),noise)
            if policy == "rebuild":
                action = "rebuild"
                anchor = model.prefill(item.keys,wanted[None],item.chart_a)
                offset = torch.zeros_like(offset)
                counts["prefills"] += 1
            else:
                candidate = patch(model,anchor,offset,slot,wanted,readers[:1],counts)
                if candidate is not None:
                    action = "patch"
                    offset = candidate
                    counts["committed_latent"] += 1
                else:
                    action = "retained"
                    counts["failed_patch"] += 1
                    if policy == "repair_rebuild":
                        action = "rebuild"
                        anchor = model.prefill(item.keys,wanted[None],item.chart_a)
                        offset = torch.zeros_like(offset)
                        counts["prefills"] += 1
            result = logits(model,anchor,readers[1:],offset[0]).argmax(-1)
        correct = result.eq(wanted)
        counts["queries"] += len(result)
        counts["joint"] += int(correct.all(-1).sum())
        counts[f"{action}_queries"] += len(result)
        counts[f"{action}_joint"] += int(correct.all(-1).sum())
        counts["untouched_exact"] += int(correct[:,TOUCHED:].all(-1).sum())
        counts["written_exact"] += int(correct[:,slot].sum())
        counts["late_joint"] += int(correct.all(-1).sum()) if i >= WRITES//2 else 0
        counts["late_queries"] += len(result) if i >= WRITES//2 else 0
        if int(wanted[slot]) == DELETED:
            counts["deletion_reads"] += len(result)
            counts["deletion_exact"] += int(correct[:,slot].sum())
        if i == len(events)-1:
            # The latent answer is scored against the same externally versioned snapshot.
            if not torch.equal(current(store,RECORDS)[0],wanted):
                raise AssertionError("Recorded events differ from final authoritative state.")
        if policy != "retrieval":
            counts["max_offset_norm"] = max(counts["max_offset_norm"],float(offset.norm()))
    counts["seconds"] = perf_counter()-start
    return counts


def run(path):
    torch.set_num_threads(1)
    weights = torch.load(path,map_location="cpu",weights_only=True)
    summary = {}
    for training in OBJECTIVES:
        group = {name:Counter() for name in POLICIES}
        for seed in SEEDS:
            rng = torch.Generator().manual_seed(seed+528901)
            model = HybridMemory().eval()
            model.load_state_dict(weights[f"{seed}:{training}"])
            for i in range(STREAMS):
                item = episode(rng,RECORDS,.65,batch=1)
                initial,events,truth = fixture(item,rng)
                for policy in POLICIES[i%len(POLICIES):]+POLICIES[:i%len(POLICIES)]:
                    row = read_stream(model,item,initial,events,truth,policy)
                    amp = row.pop("max_offset_norm",0.)
                    group[policy].update(row)
                    group[policy]["max_offset_norm"] = max(group[policy]["max_offset_norm"],amp)
        summary[training] = group
        print(training,{k:(v["joint"],v["prefills"]) for k,v in group.items()},flush=True)
    checkpoint = sha256(path.read_bytes()).hexdigest()
    index = CatalogueIndex().extend([
        CatalogueEntry.create(f"delta.long_stream.{name}","motif",
                              "Versioned recall over repeated writes and fallback reconstruction",
                              tags=("recurrent_delta","versioned_memory","long_stream",name),
                              evidence={"artifact_sha256":checkpoint,"results":data})
        for name,data in summary.items()
    ])
    return {"source_sha256":sha256(Path(__file__).read_bytes()).hexdigest(),
            "artifact_sha256":checkpoint,"streams_per_checkpoint":STREAMS,"writes":WRITES,
            "reads_per_write":READS_PER_WRITE,"records":RECORDS,"touched":TOUCHED,
            "results":summary,"motif_catalogue":index.as_dict()}


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("checkpoint",type=Path)
    p.add_argument("output",type=Path)
    a = p.parse_args()
    a.output.write_text(json.dumps(run(a.checkpoint),indent=2,allow_nan=False)+"\n",encoding="utf8")
