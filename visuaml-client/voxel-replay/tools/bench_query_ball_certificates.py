"""Bound how a fixed-bank hybrid memory read changes when its query moves."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import torch
from torch.nn import functional as F
from train_hybrid_editable_memory import HybridMemory, SEEDS, episode

RADII = (0., .02, .1, .25, .5)
WRITES, DOSE, BATCHES, TOL = 8, .65, 24, 1e-4


def read(model, state, query, offset):
    score = model.temperature.exp() * (query @ state.address.transpose(-1,-2))
    attention = score.softmax(-1) @ state.facts
    alpha = model.attention_weight.sigmoid()
    return model.delta.output_scale.exp() * (alpha*attention + (1-alpha)*(query @ (state.recurrent+offset)))


def robust_slacks(model, state, offset, original_logits, winner, radius):
    """Pairwise lower margin bounds for a Euclidean query ball, in exact arithmetic."""
    scale = model.delta.output_scale.exp()
    alpha = model.attention_weight.sigmoid()
    bank = state.facts[:,None,:,:]
    b,n,s,c = bank.shape[0],winner.shape[1],state.facts.shape[1],state.facts.shape[2]
    reference = bank.expand(b,n,s,c).gather(-1,winner[:,:,None,None].expand(b,n,s,1))
    differences = reference - bank
    value_range = differences.amax(dim=2) - differences.amin(dim=2)
    max_address = state.address.norm(dim=-1).amax(-1)[:,None,None]
    matrix = (state.recurrent+offset).transpose(-1,-2)
    winner_matrix = matrix.gather(1,winner[:,:,None].expand(-1,-1,matrix.shape[-1]))
    pair_norm = (winner_matrix[:,:,None,:] - matrix[:,None,:,:]).norm(dim=-1)
    lipschitz = scale * (alpha * model.temperature.exp() * max_address * value_range + (1-alpha)*pair_norm)
    margin = original_logits.gather(-1,winner.unsqueeze(-1)) - original_logits
    mask = F.one_hot(winner,original_logits.shape[-1]).bool()
    return (margin-radius*lipschitz).masked_fill(mask,float('inf')).amin(-1), margin, lipschitz


@torch.no_grad()
def run(checkpoint):
    torch.set_num_threads(1)
    native=torch.load(checkpoint,map_location='cpu',weights_only=True)
    rows=[]; max_native_gap=0.; max_bound_excess=0.; max_delta_excess=0.
    for seed in SEEDS:
        model=HybridMemory().eval(); model.load_state_dict(native[f'{seed}:cross_context'])
        data_gen=torch.Generator().manual_seed(seed+2_764_153)
        noise_gen=torch.Generator().manual_seed(seed+2_764_154)
        stats={r:{k:0 for k in ('eligible','clean_moved_correct','edited_stable','naive_certified',
              'naive_false_positive','robust_certified','robust_false_positive','bound_violations')} for r in RADII}
        for _ in range(BATCHES):
            item=episode(data_gen,14,1.25)
            source=model.prefill(item.keys,item.old,item.chart_a)
            state=model.prefill(item.keys,item.old,item.chart_b)
            offset=model.edit(source,item.replacements,WRITES,DOSE)
            q=state.address
            clean=model.logits(state); post=model.logits(state,offset)
            max_native_gap=max(max_native_gap,float((read(model,state,q,offset)-post).abs().max()))
            winner=clean.argmax(-1)
            eligible=(winner==item.old) & (torch.arange(item.keys.shape[1])[None,:]>=WRITES)
            direction=F.normalize(torch.randn(q.shape,generator=noise_gen),dim=-1)
            for radius in RADII:
                moved=q+radius*direction
                actual_radius=(moved-q).norm(dim=-1)
                max_delta_excess=max(max_delta_excess,float((actual_radius-radius).clamp_min(0).max()))
                # Use a 1e-6 cushion for the sampled vector's float32 rounding.
                bound_radius=radius+1e-6
                changed_clean=read(model,state,moved,torch.zeros_like(offset))
                changed=read(model,state,moved,offset)
                slack,margin,lipschitz=robust_slacks(model,state,offset,post,winner,bound_radius)
                naive,_,_=robust_slacks(model,state,offset,post,winner,0.)
                changed_margin=changed.gather(-1,winner.unsqueeze(-1))-changed
                excess=(margin-changed_margin-bound_radius*lipschitz).clamp_min(0)
                max_bound_excess=max(max_bound_excess,float(excess.max()))
                stable=changed.argmax(-1)==winner
                robust=slack>TOL; naive=naive>TOL
                st=stats[radius]; st['eligible']+=int(eligible.sum())
                st['clean_moved_correct']+=int((eligible & (changed_clean.argmax(-1)==winner)).sum())
                st['edited_stable']+=int((eligible & stable).sum())
                st['naive_certified']+=int((eligible & naive).sum())
                st['naive_false_positive']+=int((eligible & naive & ~stable).sum())
                st['robust_certified']+=int((eligible & robust).sum())
                st['robust_false_positive']+=int((eligible & robust & ~stable).sum())
                st['bound_violations']+=int((eligible & (excess.amax(-1)>TOL)).sum())
        for radius in RADII: rows.append({'seed':seed,'radius':radius,**stats[radius]})
        print(f'Completed checkpoint {seed}',flush=True)
    if max_native_gap>TOL or max_bound_excess>TOL or max_delta_excess>1e-6:
        raise RuntimeError('execution, perturbation radius, or bound check failed')
    return {'checkpoint_sha256':sha256(checkpoint.read_bytes()).hexdigest(),
       'source_sha256':sha256(Path(__file__).read_bytes()).hexdigest(),'torch':torch.__version__,
       'device':'cpu','data_seed_offset':2764153,'noise_seed_offset':2764154,
       'batches_per_seed':BATCHES,'writes':WRITES,'dose':DOSE,'radii':RADII,
       'tolerance':TOL,'radius_rounding_cushion':1e-6,'max_native_gap':max_native_gap,
       'max_bound_excess':max_bound_excess,'max_delta_excess':max_delta_excess,'rows':rows}

if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('checkpoint',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(run(a.checkpoint),indent=2,allow_nan=False)+'\n',encoding='utf-8')
