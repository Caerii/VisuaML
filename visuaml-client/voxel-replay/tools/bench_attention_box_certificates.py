"""Tighter query-ball bounds using independently bounded attention logits."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import torch
from torch.nn import functional as F
from bench_query_ball_certificates import read, robust_slacks, RADII, WRITES, DOSE, BATCHES, TOL
from train_hybrid_editable_memory import HybridMemory, SEEDS, episode


def box_attention_min(low, high, values):
    """Lower expectation of -1/0/1 values over independent logit intervals."""
    # A common shift preserves all ratios and prevents overflow in exp.
    shift = high.amax(dim=-2, keepdim=True)
    lo, hi = (low-shift).exp(), (high-shift).exp()
    pos=(values>0); neg=(values<0); zero=(values==0)
    p=(lo*pos).sum(-2); n=(hi*neg).sum(-2)
    zlo=(lo*zero).sum(-2); zhi=(hi*zero).sum(-2)
    return torch.minimum((p-n)/(p+n+zlo), (p-n)/(p+n+zhi))


def attention_box_slack(model,state,offset,winner,radius):
    """Bounds post-edit class margins over a ball, in real arithmetic."""
    q=state.address.double(); address=state.address.double(); facts=state.facts.double()
    temperature=model.temperature.double().exp(); alpha=model.attention_weight.double().sigmoid()
    scale=model.delta.output_scale.double().exp()
    z=temperature*(q @ address.transpose(-1,-2))
    zradius=radius*temperature*address.norm(dim=-1)[:,None,:]
    low=(z-zradius).unsqueeze(-1); high=(z+zradius).unsqueeze(-1)
    b,n,s,c=q.shape[0],q.shape[1],facts.shape[1],facts.shape[2]
    bank=facts[:,None,:,:]
    ref=bank.expand(b,n,s,c).gather(-1,winner[:,:,None,None].expand(b,n,s,1))
    v=ref-bank
    attention_lower=box_attention_min(low,high,v)
    matrix=(state.recurrent+offset).double().transpose(-1,-2)
    chosen=matrix.gather(1,winner[:,:,None].expand(-1,-1,matrix.shape[-1]))
    difference=chosen[:,:,None,:]-matrix[:,None,:,:]
    recurrent_lower=(q[:,:,None,:]*difference).sum(-1)-radius*difference.norm(dim=-1)
    lower=scale*(alpha*attention_lower+(1-alpha)*recurrent_lower)
    mask=F.one_hot(winner,c).bool()
    return lower.masked_fill(mask,float('inf')).amin(-1), lower


@torch.no_grad()
def run(checkpoint,prior_path):
    torch.set_num_threads(1)
    native=torch.load(checkpoint,map_location='cpu',weights_only=True)
    prior=json.loads(prior_path.read_text(encoding='utf-8'))
    prior_rows={(r['seed'],r['radius']):r for r in prior['rows']}
    rows=[]; max_violation=0.; mismatch=0
    for seed in SEEDS:
        model=HybridMemory().eval();model.load_state_dict(native[f'{seed}:cross_context'])
        data_gen=torch.Generator().manual_seed(seed+2764153)
        noise_gen=torch.Generator().manual_seed(seed+2764154)
        keys=('eligible','old_certified','box_certified','combined_certified','stable',
              'box_false_positive','combined_false_positive','bound_violations')
        stats={r:{k:0 for k in keys} for r in RADII}
        for _ in range(BATCHES):
            item=episode(data_gen,14,1.25)
            source=model.prefill(item.keys,item.old,item.chart_a)
            state=model.prefill(item.keys,item.old,item.chart_b)
            offset=model.edit(source,item.replacements,WRITES,DOSE)
            q=state.address; clean=model.logits(state); post=model.logits(state,offset)
            winner=clean.argmax(-1)
            eligible=(winner==item.old) & (torch.arange(item.keys.shape[1])[None,:]>=WRITES)
            direction=F.normalize(torch.randn(q.shape,generator=noise_gen),dim=-1)
            for radius in RADII:
                r=radius+1e-6
                actual=read(model,state,q+radius*direction,offset)
                old,_,_=robust_slacks(model,state,offset,post,winner,r)
                box,lower=attention_box_slack(model,state,offset,winner,r)
                observed=actual.gather(-1,winner.unsqueeze(-1))-actual
                excess=(lower-observed.double()).clamp_min(0)
                max_violation=max(max_violation,float(excess.max()))
                stable=actual.argmax(-1)==winner
                old_cert=old>TOL; box_cert=box>TOL; combined=old_cert|box_cert
                st=stats[radius];st['eligible']+=int(eligible.sum());st['stable']+=int((eligible&stable).sum())
                st['old_certified']+=int((eligible&old_cert).sum());st['box_certified']+=int((eligible&box_cert).sum())
                st['combined_certified']+=int((eligible&combined).sum())
                st['box_false_positive']+=int((eligible&box_cert&~stable).sum())
                st['combined_false_positive']+=int((eligible&combined&~stable).sum())
                st['bound_violations']+=int((eligible&(excess.amax(-1)>TOL)).sum())
        for radius in RADII:
            st=stats[radius]; old=prior_rows[(seed,radius)]
            for key, prior_key in [('eligible','eligible'),('old_certified','robust_certified'),('stable','edited_stable')]:
                mismatch+=abs(st[key]-old[prior_key])
            rows.append({'seed':seed,'radius':radius,**st})
        print(f'Completed checkpoint {seed}',flush=True)
    if max_violation>TOL or mismatch: raise RuntimeError('box bound or prior reproduction failed')
    return {'checkpoint_sha256':sha256(checkpoint.read_bytes()).hexdigest(),
            'prior_sha256':sha256(prior_path.read_bytes()).hexdigest(),
            'source_sha256':sha256(Path(__file__).read_bytes()).hexdigest(),
            'torch':torch.__version__,'device':'cpu','max_bound_violation':max_violation,
            'prior_aggregate_mismatch':mismatch,'radius_rounding_cushion':1e-6,
            'tolerance':TOL,'rows':rows}

if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('checkpoint',type=Path)
    p.add_argument('prior',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(run(a.checkpoint,a.prior),indent=2,allow_nan=False)+'\n',encoding='utf8')
