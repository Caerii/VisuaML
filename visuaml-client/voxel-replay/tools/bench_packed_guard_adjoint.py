"""Verify packed backward rows against the same native edit algorithm."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from bench_attention_key_value_interaction import NativeGPT, PROMPTS
from bench_factual_acquisition import FIELDS, HELD, joint
from bench_guarded_attention_generation import natural_case
from bench_prospective_factual_refinement import clock
from bench_qwen_matched_cache_placement import greedy_batch
from bench_selective_guard_refresh import differentiated_rows, select
from qwen_attention_code_edit import Site, code_records
from qwen_attention_write_transfer import CONTEXTS, context, unchanged
from qwen_donor_free_attention import readouts
from qwen_donor_free_memory import clone_graph, margin
from qwen_reversible_attention import RADIUS, ROUNDS, selected_cache
from trace_qwen_memory_edit import Experiment
from visuaml.fast_weights import bounded_step
from visuaml.fast_weights.branch_adjoint import independent_query_rows


MODES = ("shared","packed")


def packed_rows(exp,base,records,case,point,audit_only=False):
    targets = (case[2][1],case[2][0],case[3])
    conditions = list(zip(case[4],targets,strict=True))
    suffixes = [q+y[:-1] for q,y in conditions]
    width = max(map(len,suffixes))
    count = len(conditions)
    sequence = torch.zeros((count,width),dtype=torch.long,device=exp.device)
    for i,seq in enumerate(suffixes):
        sequence[i,:len(seq)] = torch.as_tensor(seq,device=exp.device)
    delta = torch.as_tensor(point,device=exp.device)
    if delta.ndim == 2:
        delta = delta.unsqueeze(0).expand(count,-1,-1)
    delta = delta.clone().requires_grad_(not audit_only)
    cache = exp.repeat_cache(base,count)
    for i,site in enumerate(records):
        cache_tensor = getattr(cache.layers[site.layer],site.fields[0])
        position = case[-1][site.region].start
        old = cache_tensor[:,site.head,position].float()
        cache_tensor[:,site.head,position] = (old+delta[:,i]).to(cache_tensor.dtype)
    progress = [[] for _ in conditions]
    for t in range(width):
        out = exp.step(sequence[:,t:t+1],cache)
        cache = clone_graph(out.past_key_values)
        for i,(q,y) in enumerate(conditions):
            j = t-len(q)+1
            if 0 <= j < len(y):
                progress[i].append(margin(out.logits[i:i+1],y[j],soft=(i == 0))[0])
    scores = torch.stack([v for path in progress for v in path]).detach().cpu().numpy()
    if audit_only:
        return scores
    jac = independent_query_rows(progress,delta)
    return scores,jac.cpu().numpy()


def derivative(exp,base,records,case,point,mode):
    if mode == "packed":
        return packed_rows(exp,base,records,case,point)
    return differentiated_rows(exp,base,records,case,point,True)


def initial_audit(exp,base,records,case,zero):
    s,js = derivative(exp,base,records,case,zero,"shared")
    p,jp = derivative(exp,base,records,case,zero,"packed")
    np.testing.assert_array_equal(s,p)
    np.testing.assert_allclose(js,jp,rtol=1e-6,atol=1e-8)
    differs = np.zeros((len(case[4]),*zero.shape),dtype=np.float32)
    differs[-1,0] = 1.3
    with torch.no_grad():
        scored = packed_rows(exp,base,records,case,differs,audit_only=True)
    protected = len(case[2][1])+len(case[2][0])
    # Only the third branch receives a physical perturbation.
    np.testing.assert_array_equal(scored[:protected],s[:protected])
    return {"score_max_error":float(np.max(np.abs(s-p))),
            "gradient_max_error":float(np.max(np.abs(js-jp))),
            "untouched_branch_error":float(np.max(np.abs(scored[:protected]-s[:protected]))),
            "perturbed_branch_margin_delta":float(np.max(np.abs(scored[protected:]-s[protected:])))}


def fit(exp,base,records,case,initial,mode):
    point = initial.copy()
    n = len(case[2][1])
    log = []
    backward_time = 0.
    for _ in range(ROUNDS):
        tick = clock(exp)
        scores,jac = derivative(exp,base,records,case,point,mode)
        backward_time += clock(exp)-tick
        entry = {"baseline":scores.tolist(),"proposal":None}
        log.append(entry)
        if np.all(scores[:n] >= 0):
            now = {"reads":readouts(exp,selected_cache(exp,base,records,case,point),case)}
            if joint(now):
                break
        step,_ = bounded_step(jac[:n],scores[:n],jac[n:],np.minimum(scores[n:]-.125,0.),.5,RADIUS)
        proposal,advanced,_ = select(exp,base,records,case,n,point,step,scores)
        if proposal is None:
            break
        entry["proposal"] = advanced.tolist()
        point = proposal
    return point,{"trace":log,"derivative_seconds":backward_time,
                  "backward_calls":len(log)*(max(len(case[2][0]),len(case[2][1]),len(case[3]))
                                             if mode == "packed" else sum(map(len,(*case[2],case[3]))))}


def native_trial(exp,records,case,initial,mode):
    start = clock(exp)
    with torch.no_grad():
        base = exp.prefill(case[1][0])
    point,receipt = fit(exp,base,records,case,initial,mode)
    stage = selected_cache(exp,base,records,case,point)
    direct = {"reads":readouts(exp,stage,case),"serial":True}
    charged = clock(exp)-start
    active = stage if joint(direct) else base
    held = [greedy_batch(exp,[active],exp.ids(text),case)[0] for text in HELD]
    return point,{**receipt,"seconds":charged,"direct":direct,"holdout":held}


def local_gpt_audit(models):
    """Use real GPT checkpoints for derivative parity only."""
    rows = []
    for label,path in models:
        exp = NativeGPT(path)
        exp.model.requires_grad_(False)
        for prompt in PROMPTS[:2]:
            cache,case = natural_case(exp,prompt)
            layer = len(exp.layers)//2
            position = len(case[1][0])//2
            width = cache.layers[layer].keys.shape[-1]
            sites = (Site(layer,0,"edited",("keys",)),Site(layer,0,"edited",("values",)))
            case = (*case[:-1],{"edited":slice(position,position+1)})
            first = np.zeros((len(sites),width),dtype=np.float32)
            audit = initial_audit(exp,cache,sites,case,first)
            rows.append({"family":label,"checkpoint":path.name,**audit})
        del exp,cache
        print(label,"derivative parity",flush=True)
    return rows


def run(a):
    torch.set_num_threads(2)
    raw = a.reference.read_bytes()
    baseline = json.loads(raw)
    frozen = a.footprint.read_bytes()
    layout = json.loads(frozen)
    tokenizer = sha256((a.qwen / "tokenizer.json").read_bytes()).hexdigest()
    if any((x["checkpoint"],x["tokenizer_sha256"]) != (a.qwen.name,tokenizer) for x in (layout,baseline)):
        raise ValueError("Frozen footprint belongs to a different native checkpoint.")
    if baseline["footprint_sha256"] != sha256(frozen).hexdigest() or tuple(baseline["holdout"]) != HELD:
        raise ValueError("Preserve the prior footprint and holdouts for paired comparison.")
    records = code_records(tuple(Site(x["layer"],x["head"],x["region"],tuple(x["fields"]))
                                for x in layout["selected_before_pruning"]))
    exp = Experiment(a.qwen,a.device)
    exp.model.set_attn_implementation("eager")
    exp.model.requires_grad_(False)
    width = exp.model.config.text_config.head_dim
    zero = np.zeros((len(records),width),dtype=np.float32)
    rows = []
    for i,row in enumerate(x for x in baseline["rows"] if "methods" in x):
        case,old = context(exp,row["fixture"],*CONTEXTS[0][1:])
        with torch.no_grad():
            base = exp.prefill(case[1][0])
        if not unchanged(readouts(exp,base,case),old):
            raise ValueError("The prior eligible case no longer matches clean recall.")
        parity = initial_audit(exp,base,records,case,zero)
        pts, result = {}, {}
        for mode in MODES if i%2 == 0 else reversed(MODES):
            pts[mode],result[mode] = native_trial(exp,records,case,zero,mode)
            entry = result[mode]
            print(row["fixture"][0],mode,joint(entry["direct"]),round(entry["seconds"],2),
                  entry["backward_calls"],sum(joint(q) for q in entry["holdout"]),flush=True)
        parity["finished_patch_max_error"] = float(np.max(np.abs(pts["shared"]-pts["packed"])))
        rows.append({"fixture":row["fixture"],"audit":parity,"modes":result})
    del exp,base
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    other = local_gpt_audit([("gpt2",a.gpt2),("distilgpt2",a.distilgpt2)])
    return {"checkpoint":a.qwen.name,"source_sha256":sha256(Path(__file__).read_bytes()).hexdigest(),
            "reference_sha256":sha256(raw).hexdigest(),"holdout":HELD,"rows":rows,
            "derivative_cross_checks":other}


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for s in ("qwen","gpt2","distilgpt2","footprint","reference","output"):
        p.add_argument(s,type=Path)
    p.add_argument("--device",default="cuda")
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args),indent=2,allow_nan=False)+"\n",encoding="utf8")
