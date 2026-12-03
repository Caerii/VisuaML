"""Test native cache edit order, conflicting revisions, and deletion markers."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from bench_distributed_factual_attention import contains_answer
from bench_factual_acquisition import joint
from bench_packed_guard_adjoint import fit
from bench_prospective_factual_refinement import clock,probe
from bench_qwen_matched_cache_placement import greedy_batch
from qwen_attention_code_edit import Site,code_records
from qwen_attention_write_transfer import CONTEXTS,QUESTIONS,cache_delta
from qwen_reversible_attention import selected_cache
from trace_qwen_memory_edit import Experiment
from visuaml.fast_weights.operator_catalogue import CatalogueEntry,CatalogueIndex
from visuaml.fast_weights.version_index import SnapshotStore


KEYS = ("notebook","archive")
ORDERS = (KEYS,tuple(reversed(KEYS)))
DELETED = "blank entry"
FIXTURES = (
    ("Austria","paper kite","amber cup","silver spoon","blue mug","wooden fork"),
    ("Greece","tin drum","stone cup","copper ring","clay bowl","linen bag"),
)
HELD = ("\nThe records clerk closed the ledger and returned downstairs.",
        "\nSomeone left a sealed envelope beside the filing cabinet.")


def text_case(exp, country, installed, wanted, target="notebook"):
    """Use installed text for addressing and authoritative values for readout."""
    header,tail = CONTEXTS[0][1:]
    archive = header+"Archive code:"
    notebook = archive+" "+installed["archive"]+".\nNotebook code:"
    text = notebook+" "+installed["notebook"]+f".\nThe country is {country}."+tail
    ids = exp.ids(text)
    stem = notebook if target == "notebook" else archive
    prefix = exp.ids(stem)
    original = exp.ids(" "+installed[target])
    positions = len(prefix),len(prefix)+1
    if len(original) != 2 or ids[:positions[-1]+1] != prefix+original:
        raise ValueError("Installed code does not have two stable token positions.")
    other = "archive" if target == "notebook" else "notebook"
    target_ids,protected = (exp.ids(" "+wanted[k]) for k in (target,other))
    if len(target_ids) != 2 or len(protected) != 2:
        raise ValueError("A requested code no longer consists of two native tokens.")
    question_text = QUESTIONS if target == "notebook" else (QUESTIONS[1],QUESTIONS[0],QUESTIONS[2])
    query = tuple(exp.ids(question) for question in question_text)
    if any(exp.ids(text+q) != ids+tokens for q,tokens in zip(question_text,query,strict=True)):
        raise ValueError("Question tokenization changed at the cache boundary.")
    spans = {name:slice(i,i+1) for name,i in zip(("first","second"),positions,strict=True)}
    return ((text,text),(ids,ids),(protected,target_ids),exp.ids(" "+country),query,spans)


def states(store):
    current = {key:store.at(key,store.tick) for key in KEYS}
    return ({key:DELETED if r.tombstone else r.payload["code"] for key,r in current.items()},
            {key:r.revision for key,r in current.items()})


def write(store,key,expected,value):
    previous = store.at(key,store.tick)
    if previous.revision != expected:
        return False
    if value is None:
        store.tombstone(key)
    else:
        store.commit(key,{"code":value})
    return True


def ordered_events(order,updates,conflict):
    return [(name,1,updates[name],"first_update") for name in order]+[
        ("notebook",1,"stale result","stale_conflict"),
        ("notebook",2,conflict,"correction"),
        ("archive",2,None,"deletion"),
    ]


def tested_reads(exp, case, active, control):
    rows = []
    for text in HELD:
        suffix = exp.ids(text)
        if any(contains_answer(exp,suffix,answer) for answer in case[2]):
            raise ValueError("Held-out continuation contains one of the expected codes.")
        measurements = greedy_batch(exp,[active,control],suffix,case)
        rows.append(dict(zip(("active","rebuild"),measurements,strict=True)))
    return rows


def run_path(exp,records,country,initial,base,order,updates,conflict,zero):
    store = SnapshotStore()
    for key,code in initial.items():
        store.commit(key,{"code":code})
    active,installed = base,initial.copy()
    last_versions = {key:1 for key in KEYS}
    trail,checkpoints = [],[]
    first_patch = None
    for key,expected,value,kind in ordered_events(order,updates,conflict):
        prior = store.head_digest
        if not write(store,key,expected,value):
            if kind != "stale_conflict" or store.head_digest != prior:
                raise AssertionError("Stale action changed the authorized state.")
            trail.append({"kind":kind,"key":key,"accepted":False,
                          "authority":states(store)[1],"active_verified":last_versions.copy()})
            continue
        if kind == "stale_conflict":
            raise AssertionError("A stale action was authorized.")
        wanted,versions = states(store)
        direct_case = text_case(exp,country,installed,wanted)
        candidate_case = text_case(exp,country,installed,wanted,key)
        before_check = probe(exp,active,direct_case)
        tick = clock(exp)
        point,receipt = fit(exp,active,records,candidate_case,zero,"packed")
        proposed = selected_cache(exp,active,records,candidate_case,point)
        admitted = probe(exp,proposed,direct_case)
        fit_seconds = clock(exp)-tick
        norm = float(cache_delta(active,proposed,records,candidate_case[-1]).norm().item())
        rebuilt_case = text_case(exp,country,wanted,wanted)
        tick = clock(exp)
        with torch.no_grad():
            rebuilt = exp.prefill(rebuilt_case[1][0])
        rebuilt_read = probe(exp,rebuilt,rebuilt_case)
        reconstruction_seconds = clock(exp)-tick
        decision = "keep_prior"
        if joint(admitted):
            active,decision,last_versions = proposed,"patch",versions.copy()
            if not checkpoints:
                first_patch = (key,point.copy())
        elif joint(rebuilt_read):
            active,installed,decision,last_versions = rebuilt,wanted.copy(),"rebuild",versions.copy()
        row = {"kind":kind,"key":key,"accepted":True,"authority":versions.copy(),"wanted":wanted,
               "active_verified":last_versions.copy(),"decision":decision,"before":before_check,
               "trial_direct":admitted,"rebuild_direct":rebuilt_read,
               "active_direct":probe(exp,active,direct_case),
               "fit_cost":fit_seconds,"rebuild_cost":reconstruction_seconds,
               "charged_seconds":fit_seconds+(reconstruction_seconds if decision == "rebuild" else 0.),
               "realized_trial_norm":norm,"backward_calls":receipt["backward_calls"]}
        row["held"] = tested_reads(exp,direct_case,active,rebuilt)
        trail.append(row)
        checkpoints.append((active,installed.copy()))
        print(country,"/".join(order),kind,key,decision,
              sum(joint(v["active"]) for v in row["held"]),flush=True)
    return {"order":order,"events":trail,"final_authority":states(store)[0],
            "audit_digest":store.head_digest},checkpoints,first_patch


def fit_independent(exp,base,country,initial,updates,first,records):
    """Apply the two separately verified clean-cache patches without refitting."""
    if any(row is None for row in first):
        return {"available":False,"reason":"Both isolated writes must pass native verification."}
    states_to_compare = []
    for order in (first,tuple(reversed(first))):
        active = base
        for key,point in order:
            target = text_case(exp,country,initial,updates,key)
            active = selected_cache(exp,active,records,target,point)
        states_to_compare.append(active)
    reference = text_case(exp,country,initial,updates)
    same = [float(cache_delta(states_to_compare[0],states_to_compare[1],records,
                             text_case(exp,country,initial,updates,key)[-1]).norm().item()) for key in KEYS]
    if any(same):
        raise AssertionError("Disjoint fixed patches did not commute.")
    direct = probe(exp,states_to_compare[0],reference)
    held = [probe(exp,states_to_compare[0],reference,s) for s in HELD]
    return {"available":True,"slot_difference_by_key":dict(zip(KEYS,same,strict=True)),
            "direct":direct,"held":held}


def summary(rows):
    counts = {}
    for kind in ("first_update","correction","deletion"):
        events = [x for row in rows for p in row["paths"] for x in p["events"] if x["kind"] == kind]
        counts[kind] = {"events":len(events),"patches":sum(x["decision"]=="patch" for x in events),
                        "rebuild_fallbacks":sum(x["decision"]=="rebuild" for x in events),
                        "kept_prior":sum(x["decision"]=="keep_prior" for x in events),
                        "direct_active":sum(joint(x["active_direct"]) for x in events),
                        "held_active":sum(joint(h["active"]) for x in events for h in x["held"]),
                        "held_rebuild":sum(joint(h["rebuild"]) for x in events for h in x["held"]),
                        "held_reads":sum(len(x["held"]) for x in events)}
    return counts


def run(a):
    torch.set_num_threads(2)
    raw = a.footprint.read_bytes()
    layout = json.loads(raw)
    tokenizer = sha256((a.checkpoint / "tokenizer.json").read_bytes()).hexdigest()
    if (layout["checkpoint"],layout["tokenizer_sha256"]) != (a.checkpoint.name,tokenizer):
        raise ValueError("Footprint is for a different native checkpoint.")
    records = code_records(tuple(Site(v["layer"],v["head"],v["region"],tuple(v["fields"]))
                                 for v in layout["selected_before_pruning"]))
    exp = Experiment(a.checkpoint,a.device)
    exp.model.set_attn_implementation("eager")
    exp.model.requires_grad_(False)
    zero = np.zeros((len(records),exp.model.config.text_config.head_dim),dtype=np.float32)
    rows = []
    for country,notebook,archive,next_notebook,next_archive,conflict in FIXTURES:
        initial,updates = dict(zip(KEYS,(notebook,archive))),dict(zip(KEYS,(next_notebook,next_archive)))
        clean_case = text_case(exp,country,initial,initial)
        with torch.no_grad():
            base = exp.prefill(clean_case[1][0])
        if not joint(probe(exp,base,clean_case)):
            print(country,"clean exact recall failed",flush=True)
            continue
        first,paths,stages = [],[],[]
        for order in ORDERS:
            branch,points,seed = run_path(exp,records,country,initial,base,order,updates,conflict,zero)
            paths.append(branch)
            stages.append(points)
            first.append(seed)
        if paths[0]["final_authority"] != paths[1]["final_authority"]:
            raise AssertionError("Write orders must have identical final authoritative values.")
        comparisons = []
        for i in range(len(stages[0])):
            x,installed_x = stages[0][i]
            y,installed_y = stages[1][i]
            status = {}
            for key in KEYS:
                a_case = text_case(exp,country,installed_x,installed_x,key)
                b_case = text_case(exp,country,installed_y,installed_y,key)
                if a_case[-1] != b_case[-1]:
                    raise AssertionError("Expected matched position spans across orders.")
                status[key] = float(cache_delta(x,y,records,a_case[-1]).norm().item())
            comparisons.append(status)
        rows.append({"country":country,"fixture":(country,notebook,archive,next_notebook,next_archive,conflict),
                     "paths":paths,"fixed_composition":fit_independent(exp,base,country,initial,updates,first,records),
                     "ordered_slot_differences":comparisons})
    totals = summary(rows)
    index = CatalogueIndex().extend([
        CatalogueEntry.create(f"attention.native_version_stream.{name}","motif",
                              "Verified native attention edits across consecutive record versions",
                              tags=("qwen","versioned_edit","write_order",name),
                              evidence={"checkpoint":a.checkpoint.name,"counts":counts})
        for name,counts in totals.items()
    ])
    return {"checkpoint":a.checkpoint.name,"source_sha256":sha256(Path(__file__).read_bytes()).hexdigest(),
            "footprint_sha256":sha256(raw).hexdigest(),"heldout":HELD,
            "deletion_marker":DELETED,"rows":rows,"totals":totals,"motif_catalogue":index.as_dict()}


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("checkpoint","footprint","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--device",default="cuda")
    a = p.parse_args()
    a.output.write_text(json.dumps(run(a),indent=2,allow_nan=False)+"\n",encoding="utf8")
