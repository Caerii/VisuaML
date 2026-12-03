"""Compare all-position and final-position key-edit gradients in Qwen."""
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

PROMPTS=(
 'The chemist sealed the sample in a glass vial and placed it in the cabinet. Later the vial was',
 'The concert ended before midnight, and the audience left through the eastern',
 'An operator checked the machine after replacing its motor. The inspection showed that it',
)
LAYERS=(3,11,23);HEADS=(0,7);RADII=(.02,.1);TOL=1e-5

@contextmanager
def capture(watched,head,mode='clean',injection=None):
    original=modeling_qwen2.eager_attention_forward;log={}
    def wrapper(module,q,k,v,mask,*args,**kwargs):
        if module is not watched:return original(module,q,k,v,mask,*args,**kwargs)
        kv=head//module.num_key_value_groups
        if mode in ('all_gradient','last_gradient'):
            qleaf=q[0,head,-1].detach().clone().requires_grad_(True)
            kleaf=k[0,kv].detach().clone().requires_grad_(True)
            q=q.clone();k=k.clone();q[0,head,-1]=qleaf;k[0,kv]=kleaf
            log.update(qleaf=qleaf,kleaf=kleaf)
        elif injection is not None:
            q=q.clone();k=k.clone();q[0,head,-1]=injection[0];k[0,kv]=injection[1]
        result,p=original(module,q,k,v,mask,*args,**kwargs)
        if mode=='last_gradient':
            result=torch.cat((result[:,:-1].detach(),result[:,-1:]),dim=1)
        log.update(q=q.detach(),k=k.detach())
        return result,p
    modeling_qwen2.eager_attention_forward=wrapper
    try:yield log
    finally:modeling_qwen2.eager_attention_forward=original


def directions(qgrad,kgrad):
    return -F.normalize(qgrad,dim=-1),-F.normalize(kgrad,dim=-1)


def run(checkpoint):
    torch.set_num_threads(2)
    model=Qwen2ForCausalLM.from_pretrained(checkpoint,local_files_only=True,attn_implementation='eager',dtype=torch.float32).eval()
    tok=AutoTokenizer.from_pretrained(checkpoint,local_files_only=True)
    for p in model.parameters():p.requires_grad_(False)
    gen=torch.Generator().manual_seed(634902)
    rows=[];max_gradient_gap=max_sham_gap=0.
    for pi,prompt in enumerate(PROMPTS):
        ids=tok(prompt,return_tensors='pt',add_special_tokens=False).input_ids
        with torch.no_grad():base=model(input_ids=ids,use_cache=False).logits[0,-1].float()
        top=base.topk(2).indices.tolist();base_margin=base[top[0]]-base[top[1]]
        base_prob=base.double().softmax(-1)
        for layer in LAYERS:
            mod=model.model.layers[layer].self_attn
            for head in HEADS:
                gradients={};origin=None
                for mode in ('all_gradient','last_gradient'):
                    with torch.enable_grad(),capture(mod,head,mode) as tape:
                        out=model(input_ids=ids,use_cache=False).logits[0,-1].float()
                        qg,kg=torch.autograd.grad(out[top[0]]-out[top[1]],(tape['qleaf'],tape['kleaf']))
                    max_gradient_gap=max(max_gradient_gap,float((out.detach()-base).abs().max()))
                    gradients[mode]=(qg.detach(),kg.detach())
                    origin=(tape['qleaf'].detach(),tape['kleaf'].detach())
                q,k=origin
                with torch.no_grad(),capture(mod,head,injection=(q,k)):
                    sham=model(input_ids=ids,use_cache=False).logits[0,-1].float()
                max_sham_gap=max(max_sham_gap,float((sham-base).abs().max()))
                random=(F.normalize(torch.randn(q.shape,generator=gen),dim=-1),
                        F.normalize(torch.randn(k.shape,generator=gen),dim=-1))
                arms={'all':directions(*gradients['all_gradient']),
                      'last':directions(*gradients['last_gradient']),'random':random}
                for radius in RADII:
                    for name,(qd,kd) in arms.items():
                        dq=radius*q.norm()*qd;dk=radius*k.norm(dim=-1,keepdim=True)*kd
                        with torch.no_grad(),capture(mod,head,injection=(q+dq,k+dk)):
                            output=model(input_ids=ids,use_cache=False).logits[0,-1].float()
                        margin=output[top[0]]-output[top[1]]
                        prob=output.double().softmax(-1)
                        allg=gradients['all_gradient'];lastg=gradients['last_gradient']
                        rows.append({'prompt_index':pi,'layer':layer,'head':head,'radius':radius,'arm':name,
                          'actual_margin_change':float(margin-base_margin),
                          'all_linear_prediction':float((allg[0]*dq).sum()+(allg[1]*dk).sum()),
                          'last_linear_prediction':float((lastg[0]*dq).sum()+(lastg[1]*dk).sum()),
                          'tv_from_clean':float((prob-base_prob).abs().sum()/2),
                          'original_top_changed':bool(output.argmax()!=top[0]),
                          'contrast_reversed':bool(output[top[0]]<output[top[1]]),
                          'key_zero_gradients':int((kd.norm(dim=-1)==0).sum()),'clean_top_ids':top})
            print(f'Completed prompt {pi+1}, layer {layer}',flush=True)
    if max(max_gradient_gap,max_sham_gap)>TOL:raise RuntimeError('gradient-forward or no-op parity failed')
    return {'checkpoint':str(checkpoint),'model_dtype':str(next(model.parameters()).dtype),
      'torch':torch.__version__,'transformers':transformers.__version__,'device':'cpu',
      'prompts':PROMPTS,'layers':LAYERS,'heads':HEADS,'radii':RADII,'seed':634902,'tolerance':TOL,
      'max_gradient_forward_gap':max_gradient_gap,'max_sham_gap':max_sham_gap,
      'source_sha256':sha256(Path(__file__).read_bytes()).hexdigest(),'rows':rows}

if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('checkpoint',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(run(a.checkpoint),indent=2,allow_nan=False)+'\n',encoding='utf8')
