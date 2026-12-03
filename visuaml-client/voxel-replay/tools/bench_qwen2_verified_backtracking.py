"""Evaluate bounded verification and backtracking for Qwen attention edits."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
import torch
import transformers
from transformers import AutoTokenizer,Qwen2ForCausalLM
from bench_qwen2_attention_gradient_edits import capture,directions

PROMPTS=(
 'After the meeting, the secretary placed the signed form in the green folder. The form was',
 'The lantern illuminated the narrow path across the garden. At the end of the path was',
 'The assistant checked the balance before adding the powder. The empty container weighed',
 'The crew closed the tunnel for repairs and directed traffic toward the',
)
LAYERS=(3,11,23);HEADS=(0,7);DOSES=(.1,.05,.025,.0125,.00625)
MIN_DROP=.01;MAX_TV=.05;PARITY=1e-5


def choose(samples):
    """Choose the first candidate that passes both observed checks."""
    for i,item in enumerate(samples):
        if item['margin_change']<=-MIN_DROP and item['tv']<=MAX_TV:
            return i
    return None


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
                start=perf_counter()
                with torch.enable_grad(),capture(mod,head,'all_gradient') as tape:
                    out=model(input_ids=ids,use_cache=False).logits[0,-1].float()
                    qg,kg=torch.autograd.grad(out[top[0]]-out[top[1]],(tape['qleaf'],tape['kleaf']))
                gradient_seconds=perf_counter()-start
                max_gradient_gap=max(max_gradient_gap,float((out.detach()-base).abs().max()))
                q=tape['qleaf'].detach();k=tape['kleaf'].detach();qd,kd=directions(qg.detach(),kg.detach())
                @torch.no_grad()
                def evaluate(dose):
                    start=perf_counter()
                    with capture(mod,head,injection=(q+dose*q.norm()*qd,k+dose*k.norm(dim=-1,keepdim=True)*kd)):
                        logits=model(input_ids=ids,use_cache=False).logits[0,-1].float()
                    prob=logits.double().softmax(-1)
                    item={'dose':dose,'margin_change':float((logits[top[0]]-logits[top[1]])-base_margin),
                          'tv':float((prob-base_prob).abs().sum()/2),'top_changed':bool(logits.argmax()!=top[0]),
                          'contrast_reversed':bool(logits[top[0]]<logits[top[1]])}
                    item['evaluation_seconds']=perf_counter()-start
                    return item
                sham=evaluate(0.);max_sham_gap=max(max_sham_gap,sham['tv'],abs(sham['margin_change']))
                samples=[evaluate(dose) for dose in DOSES]
                index=choose(samples)
                rows.append({'prompt_index':pi,'layer':layer,'head':head,'clean_top_ids':top,
                  'gradient_seconds':gradient_seconds,'sham_seconds':sham['evaluation_seconds'],'samples':samples,
                  'selected_index':index,'selected_dose':None if index is None else samples[index]['dose'],
                  'adaptive_candidate_evaluations':len(samples) if index is None else index+1,
                  'adaptive_observed_seconds':sum(x['evaluation_seconds'] for x in samples[:len(samples) if index is None else index+1]),
                  'zero_key_directions':int((kd.norm(dim=-1)==0).sum())})
            print(f'Completed prompt {pi+1}, layer {layer}',flush=True)
    if max(max_gradient_gap,max_sham_gap)>PARITY:raise RuntimeError('gradient or no-op parity failed')
    return {'checkpoint':str(checkpoint),'model_dtype':str(next(model.parameters()).dtype),'torch':torch.__version__,
      'transformers':transformers.__version__,'device':'cpu','prompts':PROMPTS,'layers':LAYERS,'heads':HEADS,
      'doses':DOSES,'minimum_margin_drop':MIN_DROP,'maximum_tv':MAX_TV,'parity_tolerance':PARITY,
      'max_gradient_forward_gap':max_gradient_gap,'max_sham_gap':max_sham_gap,
      'source_sha256':sha256(Path(__file__).read_bytes()).hexdigest(),
      'gradient_source_sha256':sha256(Path(__file__).with_name('bench_qwen2_attention_gradient_edits.py').read_bytes()).hexdigest(),
      'rows':rows}

if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('checkpoint',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(run(a.checkpoint),indent=2,allow_nan=False)+'\n',encoding='utf8')
