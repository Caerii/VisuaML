"""Match all-position edit gain to final-position edit gain in Qwen."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import torch
import transformers
from transformers import AutoTokenizer,Qwen2ForCausalLM
from bench_qwen2_attention_gradient_edits import capture,directions

PROMPTS=(
 'The mechanic locked the workshop after checking the tools. In the morning the tools were',
 'The small island was visible through the fog, just beyond the',
 'The researchers compared the control group with the treated group. The final results showed',
)
LAYERS=(3,11,23);HEADS=(0,7);GRID=(0.,.025,.05,.075,.1);BISECTIONS=7;MATCH_TOL=.001;PARITY_TOL=1e-5


def choose_bracket(samples,target):
    ordered=sorted(samples,key=lambda x:x[0])
    return next(((a,b) for a,b in zip(ordered,ordered[1:]) if (a[1]['margin_change']-target)*(b[1]['margin_change']-target)<=0),None)


def run(checkpoint):
    torch.set_num_threads(2)
    model=Qwen2ForCausalLM.from_pretrained(checkpoint,local_files_only=True,attn_implementation='eager',dtype=torch.float32).eval()
    tokenizer=AutoTokenizer.from_pretrained(checkpoint,local_files_only=True)
    for p in model.parameters():p.requires_grad_(False)
    rows=[];max_gradient_gap=max_sham_gap=0.
    for pi,prompt in enumerate(PROMPTS):
        ids=tokenizer(prompt,return_tensors='pt',add_special_tokens=False).input_ids
        with torch.no_grad():base=model(input_ids=ids,use_cache=False).logits[0,-1].float()
        top=base.topk(2).indices.tolist();base_margin=base[top[0]]-base[top[1]];base_prob=base.double().softmax(-1)
        for layer in LAYERS:
            mod=model.model.layers[layer].self_attn
            for head in HEADS:
                gradients={}
                for mode in ('all_gradient','last_gradient'):
                    with torch.enable_grad(),capture(mod,head,mode) as tape:
                        out=model(input_ids=ids,use_cache=False).logits[0,-1].float()
                        qg,kg=torch.autograd.grad(out[top[0]]-out[top[1]],(tape['qleaf'],tape['kleaf']))
                    max_gradient_gap=max(max_gradient_gap,float((out.detach()-base).abs().max()))
                    gradients[mode]=(qg.detach(),kg.detach())
                    q=tape['qleaf'].detach();k=tape['kleaf'].detach()
                all_dir=directions(*gradients['all_gradient']);last_dir=directions(*gradients['last_gradient'])
                @torch.no_grad()
                def evaluate(direction,dose):
                    dq=direction[0]*dose*q.norm();dk=direction[1]*dose*k.norm(dim=-1,keepdim=True)
                    with capture(mod,head,injection=(q+dq,k+dk)):
                        logits=model(input_ids=ids,use_cache=False).logits[0,-1].float()
                    return {'margin_change':float((logits[top[0]]-logits[top[1]])-base_margin),
                            'tv':float((logits.double().softmax(-1)-base_prob).abs().sum()/2),
                            'top_changed':bool(logits.argmax()!=top[0]),
                            'contrast_reversed':bool(logits[top[0]]<logits[top[1]])}
                target=evaluate(last_dir,.1);sham=evaluate(all_dir,0.)
                max_sham_gap=max(max_sham_gap,sham['tv'],abs(sham['margin_change']))
                samples=[(dose,evaluate(all_dir,dose)) for dose in GRID]
                bracket=choose_bracket(samples,target['margin_change'])
                if bracket is not None:
                    left,right=bracket
                    for _ in range(BISECTIONS):
                        mid=(left[0]+right[0])/2;value=(mid,evaluate(all_dir,mid));samples.append(value)
                        if (left[1]['margin_change']-target['margin_change'])*(value[1]['margin_change']-target['margin_change'])<=0:right=value
                        else:left=value
                dose,all_result=min(samples,key=lambda x:abs(x[1]['margin_change']-target['margin_change']))
                error=abs(all_result['margin_change']-target['margin_change'])
                rows.append({'prompt_index':pi,'layer':layer,'head':head,'matched':error<=MATCH_TOL,
                    'matched_all_dose':dose,'target_margin_abs_error':error,'bracket_found':bracket is not None,
                    'target_final_position':target,'matched_all_positions':all_result,
                    'calibration_evaluations':len(samples),
                    'all_samples':[{'dose':d,**v} for d,v in sorted(samples,key=lambda x:x[0])],
                    'zero_gradient_keys_all':int((all_dir[1].norm(dim=-1)==0).sum()),
                    'zero_gradient_keys_last':int((last_dir[1].norm(dim=-1)==0).sum()),'clean_top_ids':top})
            print(f'Completed prompt {pi+1}, layer {layer}',flush=True)
    if max(max_gradient_gap,max_sham_gap)>PARITY_TOL:raise RuntimeError('gradient forward or sham parity failed')
    return {'checkpoint':str(checkpoint),'model_dtype':str(next(model.parameters()).dtype),'torch':torch.__version__,
      'transformers':transformers.__version__,'device':'cpu','prompts':PROMPTS,'layers':LAYERS,'heads':HEADS,
      'grid':GRID,'bisection_steps':BISECTIONS,'match_tolerance':MATCH_TOL,'parity_tolerance':PARITY_TOL,
      'max_gradient_forward_gap':max_gradient_gap,'max_sham_gap':max_sham_gap,
      'source_sha256':sha256(Path(__file__).read_bytes()).hexdigest(),
      'gradient_source_sha256':sha256(Path(__file__).with_name('bench_qwen2_attention_gradient_edits.py').read_bytes()).hexdigest(),
      'rows':rows}

if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('checkpoint',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(run(a.checkpoint),indent=2,allow_nan=False)+'\n',encoding='utf8')
