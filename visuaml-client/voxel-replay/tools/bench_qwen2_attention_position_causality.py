"""Causally isolate earlier versus final attention-position effects in Qwen."""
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
 'The librarian returned the atlas to its wooden shelf. The next visitor looked for the atlas near the',
 'After the rain stopped, the construction crew checked the road. They found that the surface was',
 'The research team placed the specimen under a microscope. Through the lens they observed',
)
LAYERS=(3,11,23);HEADS=(0,7,13);RADII=(.1,.25);TOL=1e-5

@contextmanager
def capture(watched,injection=None,restore=None,gradient=False):
    original=modeling_qwen2.eager_attention_forward;log={}
    def wrapper(module,q,k,v,mask,*args,**kwargs):
        if module is not watched:return original(module,q,k,v,mask,*args,**kwargs)
        if injection is not None:
            head,new_q,new_k=injection;q=q.clone();k=k.clone()
            q[0,head,-1]=new_q.to(q);k[0,head//module.num_key_value_groups]=new_k.to(k)
        result,p=original(module,q,k,v,mask,*args,**kwargs)
        if restore is not None:
            mode,reference=restore;result=result.clone()
            if mode in ('earlier','all'):result[:,:-1]=reference[:,:-1]
            if mode in ('last','all'):result[:,-1]=reference[:,-1]
        if gradient:result=result.detach().requires_grad_(True)
        log.update(q=q.detach(),k=k.detach(),read=result)
        return result,p
    modeling_qwen2.eager_attention_forward=wrapper
    try:yield log
    finally:modeling_qwen2.eager_attention_forward=original


def decompose(full,earlier_only,last_only):
    return full-earlier_only-last_only


def run(checkpoint):
    torch.set_num_threads(2)
    model=Qwen2ForCausalLM.from_pretrained(checkpoint,local_files_only=True,attn_implementation='eager',dtype=torch.float32).eval()
    tok=AutoTokenizer.from_pretrained(checkpoint,local_files_only=True)
    for p in model.parameters():p.requires_grad_(False)
    gen=torch.Generator().manual_seed(512874)
    rows=[];max_forward_gap=max_restore_gap=max_lastlayer_earlier=0.
    for pi,prompt in enumerate(PROMPTS):
        ids=tok(prompt,return_tensors='pt',add_special_tokens=False).input_ids
        with torch.no_grad():base=model(input_ids=ids,use_cache=False).logits[0,-1].float()
        top=base.topk(2).indices.tolist();base_margin=base[top[0]]-base[top[1]]
        for layer in LAYERS:
            mod=model.model.layers[layer].self_attn
            with torch.enable_grad(),capture(mod,gradient=True) as tape:
                glogits=model(input_ids=ids,use_cache=False).logits[0,-1].float()
                grad=torch.autograd.grad(glogits[top[0]]-glogits[top[1]],tape['read'])[0][0].detach()
            max_forward_gap=max(max_forward_gap,float((glogits.detach()-base).abs().max()))
            clean=tape['read'].detach();q=tape['q'];k=tape['k']
            for head in HEADS:
                kv=head//mod.num_key_value_groups;qs=q[0,head,-1].float();ks=k[0,kv].float()
                qdir=F.normalize(torch.randn(qs.shape,generator=gen),dim=-1)
                kdir=F.normalize(torch.randn(ks.shape,generator=gen),dim=-1)
                for radius in RADII:
                    new_q=qs+radius*qs.norm()*qdir;new_k=ks+radius*ks.norm(dim=-1,keepdim=True)*kdir
                    inj=(head,new_q,new_k);outputs={};reads={}
                    for mode in ('full','earlier','last','all'):
                        restoration=None if mode=='full' else (mode,clean)
                        with torch.no_grad(),capture(mod,inj,restoration) as modified:
                            outputs[mode]=model(input_ids=ids,use_cache=False).logits[0,-1].float()
                        reads[mode]=modified['read'][0].detach()
                    max_restore_gap=max(max_restore_gap,float((outputs['all']-base).abs().max()),float((reads['all']-clean[0]).abs().max()))
                    change=lambda x:float((outputs[x][top[0]]-outputs[x][top[1]])-base_margin)
                    full=change('full');earlier_only=change('last');last_only=change('earlier')
                    delta=reads['full']-clean[0]
                    earlier_pred=float((delta[:-1]*grad[:-1]).sum());last_pred=float((delta[-1]*grad[-1]).sum())
                    if layer==LAYERS[-1]:max_lastlayer_earlier=max(max_lastlayer_earlier,abs(earlier_only))
                    rows.append({'prompt_index':pi,'layer':layer,'head':head,'kv_head':kv,'radius':radius,
                       'clean_top_ids':top,'full_change':full,'earlier_only_change':earlier_only,
                       'last_only_change':last_only,'nonadditive_interaction':decompose(full,earlier_only,last_only),
                       'earlier_gradient_prediction':earlier_pred,'last_gradient_prediction':last_pred,
                       'earlier_changed_read_norm':float(delta[:-1].norm()),
                       'full_top_changed':bool(outputs['full'].argmax()!=top[0]),
                       'earlier_only_top_changed':bool(outputs['last'].argmax()!=top[0]),
                       'last_only_top_changed':bool(outputs['earlier'].argmax()!=top[0])})
            print(f'Completed prompt {pi+1}, layer {layer}',flush=True)
    if max(max_forward_gap,max_restore_gap,max_lastlayer_earlier)>TOL:
        raise RuntimeError('gradient forward, full restoration, or last-layer causal check failed')
    return {'checkpoint':str(checkpoint),'model_dtype':str(next(model.parameters()).dtype),'torch':torch.__version__,
      'transformers':transformers.__version__,'device':'cpu','prompts':PROMPTS,'layers':LAYERS,'heads':HEADS,
      'radii':RADII,'seed':512874,'tolerance':TOL,'max_gradient_forward_gap':max_forward_gap,
      'max_full_restore_gap':max_restore_gap,'max_last_layer_earlier_effect':max_lastlayer_earlier,
      'source_sha256':sha256(Path(__file__).read_bytes()).hexdigest(),'rows':rows}

if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('checkpoint',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(run(a.checkpoint),indent=2,allow_nan=False)+'\n',encoding='utf8')
