"""Probe continuous attention bounds on native Qwen2 grouped-query attention head reads."""
from argparse import ArgumentParser
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import torch
from torch.nn import functional as F
import transformers
from transformers import AutoTokenizer,Qwen2ForCausalLM
from transformers.models.qwen2 import modeling_qwen2
from visuaml.fast_weights.attention_bounds import softmax_box_min

PROMPTS=(
 'The gardener watered the seedlings before the afternoon heat. By evening their soil was',
 'The technician replaced a damaged cable and restarted the printer. The next test page',
 'Mira left her notebook on the kitchen shelf, then went outside. The notebook remained on the',
)
LAYERS=(3,11,23);HEADS=(0,7,13);RADII=(.02,.1,.25);STEPS=12;TOL=1e-4

@contextmanager
def capture(selected,injection=None):
    original=modeling_qwen2.eager_attention_forward; log={}
    def wrapped(module,q,k,v,mask,*args,**kwargs):
        if module not in selected:return original(module,q,k,v,mask,*args,**kwargs)
        if injection is not None and module is injection[0]:
            _,head,new_q,new_k=injection
            q=q.clone();k=k.clone();q[0,head,-1]=new_q.to(q);k[0,head // module.num_key_value_groups]=new_k.to(k)
        result,p=original(module,q,k,v,mask,*args,**kwargs)
        log[selected[module]]={'q':q.detach().clone(),'k':k.detach().clone(),
           'v':v.detach().clone(),'read':result.detach().clone(),'p':p.detach().clone(),
           'scale':float(kwargs.get('scaling',module.scaling))}
        return result,p
    modeling_qwen2.eager_attention_forward=wrapped
    try:yield log
    finally:modeling_qwen2.eager_attention_forward=original


def score(q,k,values,scale):return ((scale*(k@q)).softmax(-1)*values).sum()


def attack(q,k,values,scale,radius,generator):
    qbudget=radius*q.norm();kbudget=radius*k.norm(dim=-1,keepdim=True)
    qdir=F.normalize(torch.randn(q.shape,generator=generator),dim=-1)
    kdir=F.normalize(torch.randn(k.shape,generator=generator),dim=-1)
    qmove=q+qbudget*qdir;kmove=k+kbudget*kdir
    best_score=score(qmove,kmove,values,scale).detach();best_q=qmove.detach();best_k=kmove.detach()
    random_score=float(best_score)
    for _ in range(STEPS):
        qmove=qmove.detach().requires_grad_(True);kmove=kmove.detach().requires_grad_(True)
        gq,gk=torch.autograd.grad(score(qmove,kmove,values,scale),(qmove,kmove))
        with torch.no_grad():
            dq=qmove-(2/STEPS)*qbudget*F.normalize(gq,dim=-1)-q
            dk=kmove-(2/STEPS)*kbudget*F.normalize(gk,dim=-1)-k
            qmove=q+dq*(qbudget/dq.norm().clamp_min(1e-12)).clamp(max=1)
            kmove=k+dk*(kbudget/dk.norm(dim=-1,keepdim=True).clamp_min(1e-12)).clamp(max=1)
            value=score(qmove,kmove,values,scale)
            if value<best_score:best_score=value.detach();best_q=qmove.detach();best_k=kmove.detach()
    return random_score,best_score,best_q,best_k,qbudget,kbudget


def run(checkpoint):
    torch.set_num_threads(2);torch.manual_seed(712451)
    model=Qwen2ForCausalLM.from_pretrained(checkpoint,local_files_only=True,attn_implementation='eager',dtype=torch.float32).eval()
    tokenizer=AutoTokenizer.from_pretrained(checkpoint,local_files_only=True)
    for p in model.parameters():p.requires_grad_(False)
    modules={model.model.layers[i].self_attn:i for i in LAYERS};gen=torch.Generator().manual_seed(830254)
    rows=[];max_reconstruction=0.;max_native=0.;max_violation=0.
    for pi,prompt in enumerate(PROMPTS):
        ids=tokenizer(prompt,return_tensors='pt',add_special_tokens=False).input_ids
        with torch.no_grad(),capture(modules) as clean:
            output=model(input_ids=ids,use_cache=False).logits[0,-1].float()
        top=output.topk(2).indices.tolist()
        for layer in LAYERS:
            x=clean[layer];mod=model.model.layers[layer].self_attn
            for head in HEADS:
                kv=head//mod.num_key_value_groups
                q=x['q'][0,head,-1].float();k=x['k'][0,kv].float();v=x['v'][0,kv].float();scale=x['scale']
                direction=mod.o_proj.weight[:,head*mod.head_dim:(head+1)*mod.head_dim].float().T @ (model.lm_head.weight[top[0]]-model.lm_head.weight[top[1]]).float()
                values=v@direction
                clean_score=score(q,k,values,scale)
                # Define the protected ordering by the clean contribution of this head.
                sign=1 if clean_score>=0 else -1;values=values*sign;direction=direction*sign;clean_score=clean_score*sign
                native_clean=x['read'][0,-1,head].float()@direction
                max_reconstruction=max(max_reconstruction,float((native_clean-clean_score).abs()))
                conditions=[]
                for radius in RADII:
                    random,best,bq,bk,qbudget,kbudget=attack(q,k,values,scale,radius,gen)
                    logits=(scale*(k.double()@q.double()))
                    # Joint independent L2 balls for query and each key.
                    err=scale*(qbudget.double()*k.double().norm(dim=-1)+kbudget.squeeze(-1).double()*q.double().norm()+qbudget.double()*kbudget.squeeze(-1).double())
                    lo,hi=softmax_box_min(logits-err,logits+err,values.double())
                    violation=max(0.,float(lo-best.double()));max_violation=max(max_violation,violation)
                    native_gap=None
                    if radius==.1:
                        with torch.no_grad(),capture(modules,(mod,head,bq,bk)) as patched:
                            patched_output=model(input_ids=ids,use_cache=False).logits[0,-1].float()
                        native_score=patched[layer]['read'][0,-1,head].float()@direction
                        native_gap=float((native_score-best).abs());max_native=max(max_native,native_gap)
                        next_token_change=bool(patched_output.argmax()!=output.argmax())
                    else:next_token_change=None
                    conditions.append({'radius':radius,'bound_lower':float(lo),'bound_bracket_width':float(hi-lo),
                        'random_score':random,'attack_score':float(best),'certified':bool(lo>TOL),
                        'attack_flipped':bool(best<=0),'bound_violation':violation,'native_read_gap':native_gap,
                        'native_next_token_changed':next_token_change})
                rows.append({'prompt_index':pi,'layer':layer,'head':head,'kv_head':kv,'shared_query_heads':mod.num_key_value_groups,'clean_score':float(clean_score),
                             'native_clean_score':float(native_clean),'chosen_next_token_ids':top,'conditions':conditions})
        print(f'Completed Qwen2 prompt {pi+1}/{len(PROMPTS)}',flush=True)
    print(f'Parity diagnostics: clean={max_reconstruction:.9g}, patched={max_native:.9g}, bound={max_violation:.9g}',flush=True)
    if max(max_reconstruction,max_native,max_violation)>TOL:raise RuntimeError('native attention or bound mismatch')
    return {'checkpoint':str(checkpoint),'model_type':model.config.model_type,'torch':torch.__version__,
        'transformers':transformers.__version__,'device':'cpu','model_dtype':str(next(model.parameters()).dtype),'prompts':PROMPTS,'layers':LAYERS,'heads':HEADS,
        'radii':RADII,'attack_steps':STEPS,'tolerance':TOL,'source_sha256':sha256(Path(__file__).read_bytes()).hexdigest(),
        'primitive_sha256':sha256(Path(__file__).parents[2].joinpath('backend/visuaml/fast_weights/attention_bounds.py').read_bytes()).hexdigest(),
        'max_clean_reconstruction_error':max_reconstruction,'max_native_patched_error':max_native,
        'max_bound_violation':max_violation,'rows':rows}

if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('checkpoint',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(run(a.checkpoint),indent=2,allow_nan=False)+'\n',encoding='utf8')
