"""Measure missing gradient paths and finite-step reversals in Qwen attention edits."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import torch
import transformers
from transformers import AutoTokenizer,Qwen2ForCausalLM
from bench_qwen2_attention_gradient_edits import capture,directions

PROMPTS=(
 'The instructor locked the classroom and left the keys with the office. The keys were kept',
 'A cyclist rode past the old mill just before the clouds began to',
 'The technician weighed the empty jar and then filled it with sand. The reading on the scale was',
 'The committee reviewed the proposal after lunch and sent its decision to the',
)
LAYERS=(3,11,23);HEADS=(0,7);EPS=.005;DOSES=(.02,.1);PARITY=1e-5


def dot(gradient,direction,q,k):
    return (gradient[0]*(direction[0]*q.norm())).sum()+(gradient[1]*(direction[1]*k.norm(dim=-1,keepdim=True))).sum()


def run(checkpoint):
    torch.set_num_threads(2)
    model=Qwen2ForCausalLM.from_pretrained(checkpoint,local_files_only=True,attn_implementation='eager',dtype=torch.float32).eval()
    tok=AutoTokenizer.from_pretrained(checkpoint,local_files_only=True)
    for p in model.parameters():p.requires_grad_(False)
    rows=[];max_gradient_gap=max_sham_gap=0.
    for pi,prompt in enumerate(PROMPTS):
        ids=tok(prompt,return_tensors='pt',add_special_tokens=False).input_ids
        with torch.no_grad():base=model(input_ids=ids,use_cache=False).logits[0,-1].float()
        top=base.topk(2).indices.tolist();base_margin=base[top[0]]-base[top[1]]
        for layer in LAYERS:
            mod=model.model.layers[layer].self_attn
            for head in HEADS:
                gradients={}
                for mode in ('all_gradient','last_gradient'):
                    with torch.enable_grad(),capture(mod,head,mode) as tape:
                        logits=model(input_ids=ids,use_cache=False).logits[0,-1].float()
                        qg,kg=torch.autograd.grad(logits[top[0]]-logits[top[1]],(tape['qleaf'],tape['kleaf']))
                    max_gradient_gap=max(max_gradient_gap,float((logits.detach()-base).abs().max()))
                    gradients[mode]=(qg.detach(),kg.detach());q=tape['qleaf'].detach();k=tape['kleaf'].detach()
                allg=gradients['all_gradient'];lastg=gradients['last_gradient']
                arms={'all':directions(*allg),'last':directions(*lastg)}
                @torch.no_grad()
                def evaluate(direction,dose):
                    dq=dose*q.norm()*direction[0];dk=dose*k.norm(dim=-1,keepdim=True)*direction[1]
                    with capture(mod,head,injection=(q+dq,k+dk)):
                        logits=model(input_ids=ids,use_cache=False).logits[0,-1].float()
                    return float((logits[top[0]]-logits[top[1]])-base_margin)
                sham=evaluate(arms['all'],0.);max_sham_gap=max(max_sham_gap,abs(sham))
                for name,direction in arms.items():
                    full=float(dot(allg,direction,q,k));last=float(dot(lastg,direction,q,k))
                    plus=evaluate(direction,EPS);minus=evaluate(direction,-EPS)
                    values={str(d):evaluate(direction,d) for d in DOSES}
                    rows.append({'prompt_index':pi,'layer':layer,'head':head,'arm':name,'clean_top_ids':top,
                      'full_derivative':full,'last_derivative':last,'earlier_derivative':full-last,
                      'finite_difference':(plus-minus)/(2*EPS),'plus':plus,'minus':minus,'dose_changes':values,
                      'key_zero_directions':int((direction[1].norm(dim=-1)==0).sum())})
            print(f'Completed prompt {pi+1}, layer {layer}',flush=True)
    if max(max_gradient_gap,max_sham_gap)>PARITY:raise RuntimeError('gradient or sham forward mismatch')
    return {'checkpoint':str(checkpoint),'model_dtype':str(next(model.parameters()).dtype),'torch':torch.__version__,
      'transformers':transformers.__version__,'device':'cpu','prompts':PROMPTS,'layers':LAYERS,'heads':HEADS,
      'epsilon':EPS,'doses':DOSES,'parity_tolerance':PARITY,'max_gradient_forward_gap':max_gradient_gap,
      'max_sham_gap':max_sham_gap,'source_sha256':sha256(Path(__file__).read_bytes()).hexdigest(),
      'gradient_source_sha256':sha256(Path(__file__).with_name('bench_qwen2_attention_gradient_edits.py').read_bytes()).hexdigest(),
      'rows':rows}

if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('checkpoint',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(run(a.checkpoint),indent=2,allow_nan=False)+'\n',encoding='utf8')
