"""Fresh-episode and adversarial test of attention-aware query certificates."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
import torch
from torch.nn import functional as F
from bench_query_ball_certificates import read,robust_slacks
from bench_attention_box_certificates import attention_box_slack
from train_hybrid_editable_memory import HybridMemory,SEEDS,episode

RADII=(.1,.25,.5)
DISTORTIONS=(.65,1.25,1.75)
WRITES,DOSE,BATCHES,STEPS,TOL=8,.65,8,12,1e-4


def margin(logits,winner):
    selected=logits.gather(-1,winner.unsqueeze(-1)).squeeze(-1)
    other=logits.masked_fill(F.one_hot(winner,logits.shape[-1]).bool(),-torch.inf).amax(-1)
    return selected-other


def attack(model,state,offset,winner,radius,start):
    """Projected margin descent; retain the worst valid query seen per read."""
    q0=state.address
    q=(q0+radius*start).detach()
    with torch.no_grad():
        best_q=q.clone(); best=margin(read(model,state,q,offset),winner)
        original=margin(read(model,state,q0,offset),winner)
        use=original<best
        best_q=torch.where(use.unsqueeze(-1),q0,best_q);best=torch.minimum(original,best)
    for _ in range(STEPS):
        q=q.detach().requires_grad_(True)
        objective=margin(read(model,state,q,offset),winner).sum()
        grad=torch.autograd.grad(objective,q)[0]
        with torch.no_grad():
            candidate=q-(2*radius/STEPS)*F.normalize(grad,dim=-1)
            delta=candidate-q0
            delta=delta*(radius/delta.norm(dim=-1,keepdim=True).clamp_min(1e-12)).clamp(max=1.)
            q=q0+delta
            result=margin(read(model,state,q,offset),winner)
            use=result<best
            best_q=torch.where(use.unsqueeze(-1),q,best_q);best=torch.minimum(best,result)
    return best_q.detach(),best.detach()


def run(checkpoint):
    torch.set_num_threads(1)
    native=torch.load(checkpoint,map_location='cpu',weights_only=True)
    rows=[];max_violation=0.;max_delta_excess=0.;max_attack_regression=0.
    for seed in SEEDS:
        model=HybridMemory().eval();model.load_state_dict(native[f'{seed}:cross_context'])
        for p in model.parameters():p.requires_grad_(False)
        for shift_index,distortion in enumerate(DISTORTIONS):
            data_gen=torch.Generator().manual_seed(seed+4187321+1000*shift_index)
            noise_gen=torch.Generator().manual_seed(seed+4187322+1000*shift_index)
            keys=('eligible','old_certified','box_certified','union_certified','random_stable',
                  'attack_stable','old_false_positive','box_false_positive','union_false_positive','bound_violations')
            stats={r:{k:0 for k in keys} for r in RADII};timing={r:{'old_seconds':0.,'box_seconds':0.} for r in RADII}
            for _ in range(BATCHES):
                with torch.no_grad():
                    item=episode(data_gen,14,distortion)
                    source=model.prefill(item.keys,item.old,item.chart_a)
                    state=model.prefill(item.keys,item.old,item.chart_b)
                    offset=model.edit(source,item.replacements,WRITES,DOSE)
                    q=state.address;clean=model.logits(state);post=model.logits(state,offset)
                    winner=clean.argmax(-1)
                    eligible=(winner==item.old)&(torch.arange(item.keys.shape[1])[None,:]>=WRITES)
                    direction=F.normalize(torch.randn(q.shape,generator=noise_gen),dim=-1)
                for radius in RADII:
                    r=radius+1e-6
                    with torch.no_grad():
                        t=perf_counter();old,_,_=robust_slacks(model,state,offset,post,winner,r);timing[radius]['old_seconds']+=perf_counter()-t
                        t=perf_counter();box,lower=attention_box_slack(model,state,offset,winner,r);timing[radius]['box_seconds']+=perf_counter()-t
                        random_logits=read(model,state,q+radius*direction,offset)
                        random_margin=margin(random_logits,winner)
                    attacked,attack_margin=attack(model,state,offset,winner,radius,direction)
                    with torch.no_grad():
                        attacked_logits=read(model,state,attacked,offset)
                        observed=attacked_logits.gather(-1,winner.unsqueeze(-1))-attacked_logits
                        excess=(lower-observed.double()).clamp_min(0)
                        max_violation=max(max_violation,float(excess.max()))
                        max_delta_excess=max(max_delta_excess,float(((attacked-q).norm(dim=-1)-radius).clamp_min(0).max()))
                        max_attack_regression=max(max_attack_regression,float((attack_margin-random_margin).clamp_min(0).max()))
                        stable=attacked_logits.argmax(-1)==winner
                        old_cert=old>TOL;box_cert=box>TOL;union=old_cert|box_cert
                        st=stats[radius];st['eligible']+=int(eligible.sum())
                        st['random_stable']+=int((eligible&(random_logits.argmax(-1)==winner)).sum())
                        st['attack_stable']+=int((eligible&stable).sum())
                        for name,cert in (('old',old_cert),('box',box_cert),('union',union)):
                            st[name+'_certified']+=int((eligible&cert).sum())
                            st[name+'_false_positive']+=int((eligible&cert&~stable).sum())
                        st['bound_violations']+=int((eligible&(excess.amax(-1)>TOL)).sum())
            for radius in RADII:rows.append({'seed':seed,'distortion':distortion,'radius':radius,**stats[radius],**timing[radius]})
            print(f'Completed checkpoint {seed}, distortion {distortion}',flush=True)
    if max_violation>TOL or max_delta_excess>1e-6 or max_attack_regression>TOL:
        raise RuntimeError('margin bound, radius or attack retention check failed')
    return {'checkpoint_sha256':sha256(checkpoint.read_bytes()).hexdigest(),
      'source_sha256':sha256(Path(__file__).read_bytes()).hexdigest(),
      'box_source_sha256':sha256(Path(__file__).with_name('bench_attention_box_certificates.py').read_bytes()).hexdigest(),
      'torch':torch.__version__,'device':'cpu','data_seed_base':4187321,'noise_seed_base':4187322,
      'distortions':DISTORTIONS,'radii':RADII,'batches_per_condition':BATCHES,'attack_steps':STEPS,
      'writes':WRITES,'dose':DOSE,'tolerance':TOL,'radius_cushion':1e-6,
      'max_bound_violation':max_violation,'max_radius_excess':max_delta_excess,
      'max_attack_regression':max_attack_regression,'rows':rows}

if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('checkpoint',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(run(a.checkpoint),indent=2,allow_nan=False)+'\n',encoding='utf8')
