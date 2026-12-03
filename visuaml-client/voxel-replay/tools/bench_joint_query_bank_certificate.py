"""Certify joint movement of hybrid queries and attention-bank addresses."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import torch
from torch.nn import functional as F
from bench_attention_box_certificates import box_attention_min,attention_box_slack
from train_hybrid_editable_memory import HybridMemory,SEEDS,episode

QR=(.1,.25); KR=(0.,.1,.3); WRITES=8; DOSE=.65; BATCHES=8; STEPS=12; TOL=1e-4


def read(model,state,offset,q,bank):
    alpha=model.attention_weight.sigmoid()
    att=(model.temperature.exp()*(q@bank.transpose(-1,-2))).softmax(-1)@state.facts
    return model.delta.output_scale.exp()*(alpha*att+(1-alpha)*(q@(state.recurrent+offset)))


def joint_bound(model,state,offset,winner,qr,kr):
    q=state.address.double();bank=state.address.double();facts=state.facts.double()
    temp=model.temperature.double().exp();alpha=model.attention_weight.double().sigmoid()
    scale=model.delta.output_scale.double().exp()
    z=temp*(q@bank.transpose(-1,-2))
    # |(q+dq) dot (k+dk) - q dot k| <= qr|k| + kr|q| + qr*kr.
    zr=temp*(qr*bank.norm(dim=-1)[:,None,:]+kr*q.norm(dim=-1)[:,:,None]+qr*kr)
    b,n,s,c=q.shape[0],q.shape[1],facts.shape[1],facts.shape[2]
    bank_values=facts[:,None,:,:]
    chosen=bank_values.expand(b,n,s,c).gather(-1,winner[:,:,None,None].expand(b,n,s,1))
    attention=box_attention_min((z-zr).unsqueeze(-1),(z+zr).unsqueeze(-1),chosen-bank_values)
    matrix=(state.recurrent+offset).double().transpose(-1,-2)
    chosen_matrix=matrix.gather(1,winner[:,:,None].expand(-1,-1,matrix.shape[-1]))
    diff=chosen_matrix[:,:,None,:]-matrix[:,None,:,:]
    recurrent=(q[:,:,None,:]*diff).sum(-1)-qr*diff.norm(dim=-1)
    lower=scale*(alpha*attention+(1-alpha)*recurrent)
    mask=F.one_hot(winner,c).bool()
    return lower.masked_fill(mask,float('inf')).amin(-1),lower


def margins(logits,winner):
    return logits.gather(-1,winner.unsqueeze(-1))-logits


def attack(model,state,offset,winner,eligible,qr,kr,qdir,kdir):
    base=state.address
    def project(x,r):
        delta=x-base
        return base+delta*(r/delta.norm(dim=-1,keepdim=True).clamp_min(1e-12)).clamp(max=1.)
    q=(base+qr*qdir).detach();k=(base+kr*kdir).detach()
    with torch.no_grad():
        random=margins(read(model,state,offset,q,k),winner)
        minimum=torch.minimum(random,margins(read(model,state,offset,base,base),winner))
        max_q=max_k=0.
    for _ in range(STEPS):
        q=q.detach().requires_grad_(True); k=k.detach().requires_grad_(True)
        m=margins(read(model,state,offset,q,k),winner)
        mask=F.one_hot(winner,m.shape[-1]).bool()
        worst=m.masked_fill(mask,float('inf')).amin(-1)
        gq,gk=torch.autograd.grad((worst*eligible).sum(),(q,k))
        with torch.no_grad():
            q=project(q-(2*qr/STEPS)*F.normalize(gq,dim=-1),qr)
            k=project(k-(2*kr/STEPS)*F.normalize(gk,dim=-1),kr)
            cur=margins(read(model,state,offset,q,k),winner)
            minimum=torch.minimum(minimum,cur)
            max_q=max(max_q,float(((q-base).norm(dim=-1)-qr).clamp_min(0).max()))
            max_k=max(max_k,float(((k-base).norm(dim=-1)-kr).clamp_min(0).max()))
    return random.detach(),minimum.detach(),max_q,max_k


def run(checkpoint):
    torch.set_num_threads(1);native=torch.load(checkpoint,map_location='cpu',weights_only=True)
    rows=[];max_q=max_k=max_violation=max_zero_gap=0.
    for seed in SEEDS:
        model=HybridMemory().eval();model.load_state_dict(native[f'{seed}:cross_context'])
        for p in model.parameters():p.requires_grad_(False)
        data_gen=torch.Generator().manual_seed(seed+5793121)
        noise_gen=torch.Generator().manual_seed(seed+5793122)
        names=('eligible','random_stable','attack_stable','fixed_bank_certified','joint_certified',
               'fixed_bank_false_positive','joint_false_positive','bound_violations')
        stats={(qr,kr):{n:0 for n in names} for qr in QR for kr in KR}
        for _ in range(BATCHES):
            with torch.no_grad():
                item=episode(data_gen,14,1.25)
                src=model.prefill(item.keys,item.old,item.chart_a)
                state=model.prefill(item.keys,item.old,item.chart_b)
                offset=model.edit(src,item.replacements,WRITES,DOSE)
                winner=model.logits(state).argmax(-1)
                eligible=(winner==item.old)&(torch.arange(item.keys.shape[1])[None,:]>=WRITES)
                qdir=F.normalize(torch.randn(state.address.shape,generator=noise_gen),dim=-1)
                kdir=F.normalize(torch.randn(state.address.shape,generator=noise_gen),dim=-1)
            for qr in QR:
                for kr in KR:
                    with torch.no_grad():
                        fixed,_=attention_box_slack(model,state,offset,winner,qr+1e-6)
                        bound,lower=joint_bound(model,state,offset,winner,qr+1e-6,kr+1e-6)
                        if kr==0:
                            zero,_=joint_bound(model,state,offset,winner,qr+1e-6,0.)
                            max_zero_gap=max(max_zero_gap,float((zero-fixed).abs().max()))
                    random,worst,qex,kex=attack(model,state,offset,winner,eligible,qr,kr,qdir,kdir)
                    max_q=max(max_q,qex);max_k=max(max_k,kex)
                    with torch.no_grad():
                        mask=F.one_hot(winner,worst.shape[-1]).bool()
                        worst_scalar=worst.masked_fill(mask,float('inf')).amin(-1)
                        random_scalar=random.masked_fill(mask,float('inf')).amin(-1)
                        excess=(lower-worst.double()).clamp_min(0)
                        max_violation=max(max_violation,float(excess.max()))
                        fixed_cert=fixed>TOL;joint_cert=bound>TOL;stable=worst_scalar>0
                        st=stats[(qr,kr)];st['eligible']+=int(eligible.sum())
                        st['random_stable']+=int((eligible&(random_scalar>0)).sum())
                        st['attack_stable']+=int((eligible&stable).sum())
                        for name,cert in (('fixed_bank',fixed_cert),('joint',joint_cert)):
                            st[name+'_certified']+=int((eligible&cert).sum())
                            st[name+'_false_positive']+=int((eligible&cert&~stable).sum())
                        st['bound_violations']+=int((eligible&(excess.amax(-1)>TOL)).sum())
        for (qr,kr),values in stats.items():rows.append({'seed':seed,'query_radius':qr,'bank_radius':kr,**values})
        print(f'Completed checkpoint {seed}',flush=True)
    if max(max_q,max_k)>1e-6 or max_violation>TOL or max_zero_gap>TOL:
        raise RuntimeError('radius, joint bound, or zero-bank reduction failed')
    return {'checkpoint_sha256':sha256(checkpoint.read_bytes()).hexdigest(),
        'source_sha256':sha256(Path(__file__).read_bytes()).hexdigest(),
        'box_source_sha256':sha256(Path(__file__).with_name('bench_attention_box_certificates.py').read_bytes()).hexdigest(),
        'torch':torch.__version__,'device':'cpu','data_seed_offset':5793121,'noise_seed_offset':5793122,
        'batches_per_seed':BATCHES,'distortion':1.25,'writes':WRITES,'dose':DOSE,'attack_steps':STEPS,
        'query_radii':QR,'bank_radii':KR,'tolerance':TOL,'radius_cushion':1e-6,
        'max_query_excess':max_q,'max_bank_excess':max_k,'max_bound_violation':max_violation,
        'max_zero_bank_reduction_error':max_zero_gap,'rows':rows}

if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('checkpoint',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(run(a.checkpoint),indent=2,allow_nan=False)+'\n',encoding='utf8')
