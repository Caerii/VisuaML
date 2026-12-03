"""Compare all-position attention gradients with native Qwen margin changes."""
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
 'The baker left the bread to cool beside an open window. A few minutes later the bread was',
 'The museum closed its west entrance for repairs, so visitors gathered at the',
 'After the storm, a volunteer examined the bridge for damage. The inspection found',
)
LAYERS=(3,11,23);HEADS=(0,7,13);RADII=(.02,.1);TOL=1e-5

@contextmanager
def capture(watched,injection=None,gradient=False):
    original=modeling_qwen2.eager_attention_forward;log={}
    def wrapper(module,q,k,v,mask,*args,**kwargs):
        if module is not watched:return original(module,q,k,v,mask,*args,**kwargs)
        if injection is not None:
            head,new_q,new_k=injection;q=q.clone();k=k.clone()
            q[0,head,-1]=new_q.to(q);k[0,head//module.num_key_value_groups]=new_k.to(k)
        result,p=original(module,q,k,v,mask,*args,**kwargs)
        if gradient:result=result.detach().requires_grad_(True)
        log.update(q=q.detach(),k=k.detach(),read=result,p=p.detach())
        return result,p
    modeling_qwen2.eager_attention_forward=wrapper
    try:yield log
    finally:modeling_qwen2.eager_attention_forward=original


def predictions(clean,patched,gradient,lens):
    delta=patched-clean
    return (delta*gradient).sum(),(delta[-1]*gradient[-1]).sum(),(delta[-1]*lens).sum()


def run(checkpoint):
    torch.set_num_threads(2);torch.manual_seed(19032)
    model=Qwen2ForCausalLM.from_pretrained(checkpoint,local_files_only=True,attn_implementation='eager',dtype=torch.float32).eval()
    tok=AutoTokenizer.from_pretrained(checkpoint,local_files_only=True)
    for p in model.parameters():p.requires_grad_(False)
    gen=torch.Generator().manual_seed(923674)
    rows=[];max_forward_gap=0.;max_sham_gap=0.;max_outside_group=0.
    for pi,prompt in enumerate(PROMPTS):
        ids=tok(prompt,return_tensors='pt',add_special_tokens=False).input_ids
        with torch.no_grad(): base=model(input_ids=ids,use_cache=False).logits[0,-1].float()
        top=base.topk(2).indices.tolist();base_margin=base[top[0]]-base[top[1]]
        for layer in LAYERS:
            mod=model.model.layers[layer].self_attn
            with torch.enable_grad(),capture(mod,gradient=True) as tape:
                g_logits=model(input_ids=ids,use_cache=False).logits[0,-1].float()
                target=g_logits[top[0]]-g_logits[top[1]]
                grad=torch.autograd.grad(target,tape['read'])[0][0].detach()
            max_forward_gap=max(max_forward_gap,float((g_logits.detach()-base).abs().max()))
            clean=tape['read'][0].detach();q=tape['q'];k=tape['k']
            lens=(mod.o_proj.weight.float().T @ (model.lm_head.weight[top[0]]-model.lm_head.weight[top[1]]).float()).reshape_as(clean[-1])
            with torch.no_grad(),capture(mod) as sham:
                sham_logits=model(input_ids=ids,use_cache=False).logits[0,-1].float()
            max_sham_gap=max(max_sham_gap,float((sham_logits-base).abs().max()),float((sham['read'][0]-clean).abs().max()))
            for head in HEADS:
                kv=head//mod.num_key_value_groups;qs=q[0,head,-1].float();ks=k[0,kv].float()
                qdir=F.normalize(torch.randn(qs.shape,generator=gen),dim=-1)
                kdir=F.normalize(torch.randn(ks.shape,generator=gen),dim=-1)
                for radius in RADII:
                    new_q=qs+radius*qs.norm()*qdir
                    new_k=ks+radius*ks.norm(dim=-1,keepdim=True)*kdir
                    with torch.no_grad(),capture(mod,(head,new_q,new_k)) as patched:
                        logits=model(input_ids=ids,use_cache=False).logits[0,-1].float()
                    changed=patched['read'][0].float()
                    group_start=kv*mod.num_key_value_groups;group_end=group_start+mod.num_key_value_groups
                    outside=torch.cat((changed[:,:group_start]-clean[:,:group_start],changed[:,group_end:]-clean[:,group_end:]),dim=1)
                    if outside.numel():max_outside_group=max(max_outside_group,float(outside.abs().max()))
                    gradient_pred,last_pred,lens_pred=predictions(clean,changed,grad,lens)
                    actual=(logits[top[0]]-logits[top[1]])-base_margin
                    rows.append({'prompt_index':pi,'layer':layer,'head':head,'kv_head':kv,'radius':radius,
                       'clean_top_ids':top,'clean_margin':float(base_margin),'actual_change':float(actual),
                       'all_gradient_prediction':float(gradient_pred),'last_gradient_prediction':float(last_pred),'direct_lens_prediction':float(lens_pred),
                       'earlier_position_change_norm':float((changed[:-1]-clean[:-1]).norm()),
                       'original_top_changed':bool(logits.argmax()!=top[0]),
                       'contrast_reversed':bool(logits[top[0]]<logits[top[1]])})
            print(f'Completed prompt {pi+1}, layer {layer}',flush=True)
    if max(max_forward_gap,max_sham_gap,max_outside_group)>TOL:raise RuntimeError('gradient, sham, or shared-group parity failed')
    return {'checkpoint':str(checkpoint),'model_dtype':str(next(model.parameters()).dtype),'torch':torch.__version__,
      'transformers':transformers.__version__,'device':'cpu','prompts':PROMPTS,'layers':LAYERS,'heads':HEADS,
      'radii':RADII,'seed':923674,'tolerance':TOL,'max_gradient_forward_gap':max_forward_gap,
      'max_sham_gap':max_sham_gap,'max_outside_group_change':max_outside_group,
      'source_sha256':sha256(Path(__file__).read_bytes()).hexdigest(),'rows':rows}

if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('checkpoint',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(run(a.checkpoint),indent=2,allow_nan=False)+'\n',encoding='utf8')
