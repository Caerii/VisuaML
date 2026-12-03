"""Fit simultaneous direct/delayed factual reads with packed exact adjoints."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from bench_distributed_factual_attention import contains_answer
from bench_factual_acquisition import FIELDS, joint
from bench_packed_guard_adjoint import fit as direct_fit,packed_rows
from bench_prospective_factual_refinement import FIXTURES,SENTINEL,clock,probe,refine
from bench_qwen_matched_cache_placement import greedy_batch,stacked_caches
from qwen_attention_code_edit import Site,code_records
from qwen_attention_write_transfer import CONTEXTS,cache_delta,context,unchanged
from qwen_continuation_aware_edit import with_delay
from qwen_donor_free_memory import clone_graph,margin
from qwen_reversible_attention import CAP,FRACTIONS,RADIUS,ROUNDS,cap_point,selected_cache
from trace_qwen_memory_edit import Experiment
from visuaml.fast_weights import bounded_step
from visuaml.fast_weights.branch_adjoint import independent_query_rows
from visuaml.fast_weights.operator_catalogue import CatalogueEntry,CatalogueIndex


HELD = ("\nThe rain had left a shallow puddle beside the entrance.",
        "\nThe filing cabinet stayed locked through lunch.",
        "\nThe second shift logged the delivery and went back to work.",
        "\nA message arrived from the other side of town. No one opened it until the afternoon.")
POLICIES = ("direct","gated","joint_fit","rebuild")


def branches(cases):
    return [(cue,tokens,i % 3 == 0)
            for case in cases
            for i,(cue,tokens) in enumerate(zip(case[4],(case[2][1],case[2][0],case[3]),strict=True))]


def path_scores(exp,cache,paths,proposals,gradients):
    width = max(len(cue)+len(answer)-1 for cue,answer,_ in paths)
    sequence = torch.zeros((proposals,len(paths),width),dtype=torch.long,device=exp.device)
    by_path = [[] for _ in paths]
    for i,(cue,answer,_) in enumerate(paths):
        tokens = cue+answer[:-1]
        sequence[:,i,:len(tokens)] = torch.as_tensor(tokens,device=exp.device)
    for t in range(width):
        out = exp.step(sequence[:,:,t].reshape(-1,1),cache)
        cache = clone_graph(out.past_key_values) if gradients else out.past_key_values
        current = out.logits[:, -1].reshape(proposals,len(paths),-1)
        for i,(cue,answer,target) in enumerate(paths):
            depth = t-len(cue)+1
            if not 0 <= depth < len(answer):
                continue
            label = answer[depth]
            scores = current[:,i].float()
            if gradients:
                by_path[i].append(margin(scores.unsqueeze(1), label, soft=target)[0])
            else:
                high,idx = scores.topk(2)
                rival = torch.where(idx[:,0] == label,high[:,1],high[:,0])
                by_path[i].append(scores[:,label]-rival)
    return by_path


def backward(exp,base,records,case,point,paths):
    cache = exp.repeat_cache(base,len(paths))
    local = torch.as_tensor(point,device=exp.device).unsqueeze(0).expand(len(paths),-1,-1).clone()
    local.requires_grad_(True)
    for i,site in enumerate(records):
        array = getattr(cache.layers[site.layer],site.fields[0])
        position = case[-1][site.region].start
        old = array[:,site.head,position].float()
        array[:,site.head,position] = (old+local[:,i]).to(array.dtype)
    rows = path_scores(exp,cache,paths,1,True)
    scores = torch.stack([v for branch in rows for v in branch]).detach().cpu().numpy()
    return scores,independent_query_rows(rows,local).cpu().numpy()


@torch.no_grad()
def forward(exp,base,records,case,options,paths):
    cache = stacked_caches(exp,[selected_cache(exp,base,records,case,p) for p in options])
    for layer in cache.layers:
        for name in FIELDS:
            x = getattr(layer,name,None)
            if x is not None:
                setattr(layer,name,x.repeat_interleave(len(paths),dim=0))
    scores = path_scores(exp,cache,paths,len(options),False)
    return torch.stack([v for row in scores for v in row],dim=-1).cpu().numpy()


def both_probes(exp,cache,case):
    return {"direct":probe(exp,cache,case),"sentinel":probe(exp,cache,case,SENTINEL)}


def joint_fit(exp,base,records,case,initial):
    paths = branches([case,with_delay(case,exp.ids(SENTINEL))])
    is_target = np.array([target for _,labels,target in paths for _ in labels])
    point = initial.copy()
    trace = []
    for _ in range(ROUNDS):
        scores,jac = backward(exp,base,records,case,point,paths)
        row = {"baseline":scores.tolist(),"trials":[]}
        trace.append(row)
        if np.all(scores[is_target] >= 0):
            checks = both_probes(exp,selected_cache(exp,base,records,case,point),case)
            if all(joint(v) for v in checks.values()):
                break
        step,residual = bounded_step(jac[is_target],scores[is_target],jac[~is_target],
                                    np.minimum(scores[~is_target]-.125,0.),.5,RADIUS)
        row["linearized_residual"] = residual
        if not np.any(step):
            break
        options = [cap_point(point + f*step.reshape(point.shape),CAP) for f in FRACTIONS]
        outcomes = forward(exp,base,records,case,options,paths)

        def cost(x):
            return float(np.maximum(.5-x[is_target],0.).sum())

        eligible = []
        for i,m in enumerate(outcomes):
            safe = bool(np.all(m[~is_target] > 0))
            if not safe and np.all(m[~is_target] >= -.125):
                guard_probes = both_probes(exp,selected_cache(exp,base,records,case,options[i]),case)
                safe = all(p["reads"]["archive"]["exact"] and p["reads"]["country"]["exact"]
                           for p in guard_probes.values())
            if safe and cost(m) < cost(scores):
                eligible.append((cost(m),i))
            row["trials"].append({"fraction":FRACTIONS[i],"scores":m.tolist(),"guard_check":safe})
        if not eligible:
            break
        _,j = min(eligible)
        point = options[j]
        row["choice"] = j
    return point,trace


def evaluate(exp,case,states):
    unique = list({id(cache):cache for cache in states.values()}.values())
    index = {id(cache):i for i,cache in enumerate(unique)}
    results = {label:[] for label in states}
    for text in HELD:
        suffix = exp.ids(text)
        if contains_answer(exp,suffix,case[2][1]):
            raise ValueError("Held-out continuation contains replacement code.")
        scores = greedy_batch(exp,unique,suffix,case)
        for label,cache in states.items():
            results[label].append(scores[index[id(cache)]])
    return results


def summarize(rows):
    totals = {}
    for policy in POLICIES:
        cases = [r for r in rows if "arms" in r]
        values = [r["arms"][policy] for r in cases]
        probes = [q for r in cases for q in r["holdout"][policy]]
        totals[policy] = {
            "cases":len(cases),
            "direct":sum(joint(x["direct"]) for x in values),
            "sentinel":sum(joint(x["sentinel"]) for x in values),
            "heldout_probes":len(probes),
            "heldout_joint":sum(joint(q) for q in probes),
            "heldout_guards":sum(q["reads"]["archive"]["exact"] and q["reads"]["country"]["exact"] for q in probes),
            "construction_seconds":sum(x["seconds"] for x in values),
        }
    return totals


def run(a):
    torch.set_num_threads(2)
    frozen = a.footprint.read_bytes()
    layout = json.loads(frozen)
    tokenizer = sha256((a.checkpoint / "tokenizer.json").read_bytes()).hexdigest()
    if (layout["checkpoint"],layout["tokenizer_sha256"]) != (a.checkpoint.name,tokenizer):
        raise ValueError("Footprint and checkpoint must match.")
    sites = tuple(Site(x["layer"],x["head"],x["region"],tuple(x["fields"]))
                  for x in layout["selected_before_pruning"])
    records = code_records(sites)
    exp = Experiment(a.checkpoint,a.device)
    exp.model.set_attn_implementation("eager")
    exp.model.requires_grad_(False)
    pairs = [(s.layer,s.head) for s in sites]
    layers = {exp.layers[l].self_attn:(i,h) for i,(l,h) in enumerate(pairs)}
    zero = np.zeros((len(records),exp.model.config.text_config.head_dim),dtype=np.float32)
    rows = []
    report = {"checkpoint":a.checkpoint.name,"source_sha256":sha256(Path(__file__).read_bytes()).hexdigest(),
              "footprint_sha256":sha256(frozen).hexdigest(),"sentinel":SENTINEL,"holdouts":HELD,"rows":rows}
    for i,fixture in enumerate(FIXTURES):
        item = context(exp,fixture,*CONTEXTS[0][1:])
        row = {"fixture":fixture}
        rows.append(row)
        if item is None:
            row["excluded"] = "tokenization"
            continue
        case,old = item
        if any(contains_answer(exp,x,case[2][1]) for x in (case[1][0],exp.ids(SENTINEL))):
            raise ValueError("Fitting history leaks the requested replacement.")
        start = clock(exp)
        with torch.no_grad():
            base = exp.prefill(case[1][0])
        clean = probe(exp,base,case)
        prefill = clock(exp)-start
        if not unchanged(clean["reads"],old):
            row["excluded"] = "clean original recall"
            print(fixture[0],row["excluded"],flush=True)
            continue
        if i == 0:
            reference,gradient = packed_rows(exp,base,records,case,zero)
            observed,observed_gradient = backward(exp,base,records,case,zero,branches([case]))
            np.testing.assert_array_equal(observed,reference)
            np.testing.assert_allclose(observed_gradient,gradient,rtol=1e-6,atol=1e-8)
            report["direct_only_parity_max_error"] = float(np.max(np.abs(gradient-observed_gradient)))
        states,arms = {},{}
        for mode in ("direct","joint_fit") if i%2 == 0 else ("joint_fit","direct"):
            t = clock(exp)
            if mode == "direct":
                point,trace = direct_fit(exp,base,records,case,zero,"packed")
            else:
                point,trace = joint_fit(exp,base,records,case,zero)
            staged = selected_cache(exp,base,records,case,point)
            checked = probe(exp,staged,case)
            admitted = joint(checked)
            actual = staged if admitted else base
            arm = {"direct":checked if admitted else clean,
                   "seconds":prefill+clock(exp)-t,
                   "trial_direct":checked,
                   "trace":trace,
                   "realized_norm":float(cache_delta(base,staged,records,case[-1]).norm().item())}
            t = clock(exp)
            arm["sentinel"] = probe(exp,actual,case,SENTINEL)
            sentinel_seconds = clock(exp)-t
            if mode == "joint_fit":
                arm["seconds"] += sentinel_seconds
            states[mode],arms[mode] = actual,arm
            if mode == "direct":
                corrected,replay = actual,None
                if admitted and not joint(arm["sentinel"]):
                    corrected,replay = refine(exp,actual,case,pairs,layers,arm["direct"],arm["sentinel"])
                t = clock(exp)
                arms["gated"] = {**(both_probes(exp,corrected,case) if replay else
                                      {"direct":arm["direct"],"sentinel":arm["sentinel"]}),
                                  "refinement":replay}
                arms["gated"]["seconds"] = (arm["seconds"]+sentinel_seconds+
                                              (replay["seconds"] if replay else 0.)+clock(exp)-t)
                states["gated"] = corrected
        t = clock(exp)
        with torch.no_grad():
            corrected = exp.prefill(case[1][1])
        arms["rebuild"] = both_probes(exp,corrected,case)
        arms["rebuild"]["seconds"] = clock(exp)-t
        states["rebuild"] = corrected
        row["arms"] = arms
        row["holdout"] = evaluate(exp,case,states)
        report["totals"] = summarize(rows)
        temp = a.output.with_suffix(".next.json")
        temp.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")
        temp.replace(a.output)
        print(fixture[0], {x:(joint(y["direct"]),joint(y["sentinel"]),round(y["seconds"],2),
                              sum(joint(q) for q in row["holdout"][x])) for x,y in arms.items()}, flush=True)
    report["totals"] = summarize(rows)
    index = CatalogueIndex().extend([
        CatalogueEntry.create(f"attention.continuation_cold_fit.{name}","motif",
                              "Edit fitting across answer-free continuation contexts",
                              tags=("qwen","factual_edit","packed_adjoint",name),
                              evidence={"checkpoint":a.checkpoint.name,"counts":counts})
        for name,counts in report["totals"].items()
    ])
    return {**report,"motif_catalogue":index.as_dict()}


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("checkpoint","footprint","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--device",default="cuda")
    a = p.parse_args()
    a.output.write_text(json.dumps(run(a),indent=2,allow_nan=False)+"\n",encoding="utf8")
