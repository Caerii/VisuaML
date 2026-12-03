"""Test verified contextual edits with earlier factual answer guards."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import torch
import transformers
from transformers import AutoTokenizer,Qwen2ForCausalLM
from bench_qwen2_attention_gradient_edits import capture,directions

GUARD1='The capital of France is'
GUARD2='The capital of France is Paris. Two plus two equals'
BASE='The capital of France is Paris. Two plus two equals four. '
CASES=(
 ('amber','violet'),('violet','maple'),('maple','silver'),('silver','amber'),
 ('green','violet'),('blue','maple'),('amber','green'),('silver','blue'),
)
LAYERS=(3,11);HEADS=(0,7);DOSES=(.1,.05,.025,.0125,.00625);TV_LIMIT=.05;GAIN=.01;PARITY=1e-5


def guard_positions(tokenizer,prompt,ids):
    result=[]
    for prefix,suffix in ((GUARD1,' Paris'),(GUARD2,' four')):
        pre=tokenizer(prefix,add_special_tokens=False).input_ids
        answer=tokenizer(suffix,add_special_tokens=False).input_ids
        if len(answer)!=1 or ids[:len(pre)]!=pre or ids[len(pre)]!=answer[0]:
            raise ValueError('guard tokenization or prefix boundary misaligned')
        result.append((len(pre)-1,answer[0]))
    return result


def pick(samples,guarded):
    for i,x in enumerate(samples):
        if x['margin_gain']>=GAIN and x['target_tv']<=TV_LIMIT and (not guarded or x['guards_preserved']):return i
    return None


def run(checkpoint):
    torch.set_num_threads(2)
    model=Qwen2ForCausalLM.from_pretrained(checkpoint,local_files_only=True,attn_implementation='eager',dtype=torch.float32).eval()
    tok=AutoTokenizer.from_pretrained(checkpoint,local_files_only=True)
    for p in model.parameters():p.requires_grad_(False)
    cases=[];rows=[];max_grad_gap=max_sham_gap=0.
    for case,(old,current) in enumerate(CASES):
        prompt=BASE+f'The registry code was {old}, then changed to {current}. An old note still says {old}. The current registry code is'
        ids=tok(prompt,return_tensors='pt',add_special_tokens=False).input_ids
        full=ids[0].tolist();answer=tok(' '+current,add_special_tokens=False).input_ids
        if len(answer)!=1 or tok(prompt+' '+current,add_special_tokens=False).input_ids!=full+answer:
            raise ValueError(f'target tokenization or prefix boundary misaligned: {current}')
        guards=guard_positions(tok,prompt,full)
        with torch.no_grad():base=model(input_ids=ids,use_cache=False).logits[0].float()
        target=answer[0];rival=int(base[-1].argmax());base_guard_correct=[bool(base[p].argmax()==a) for p,a in guards]
        eligible=(rival!=target and all(base_guard_correct))
        cases.append({'case':case,'prompt':prompt,'old_code':old,'current_code':current,'target_id':target,
           'clean_top_id':rival,'clean_target_margin':float(base[-1,target]-base[-1,rival]),
           'guard_positions':guards,'clean_guards_correct':base_guard_correct,'eligible':eligible})
        if not eligible:
            print(f'Case {case}: ineligible',flush=True);continue
        base_prob=base[-1].double().softmax(-1)
        guard_probs=[base[p].double().softmax(-1) for p,_ in guards]
        base_margin=base[-1,target]-base[-1,rival]
        for layer in LAYERS:
            mod=model.model.layers[layer].self_attn
            for head in HEADS:
                with torch.enable_grad(),capture(mod,head,'all_gradient') as tape:
                    out=model(input_ids=ids,use_cache=False).logits[0].float()
                    # Negative gradient of rival minus target increases the desired margin.
                    qg,kg=torch.autograd.grad(out[-1,rival]-out[-1,target],(tape['qleaf'],tape['kleaf']))
                max_grad_gap=max(max_grad_gap,float((out.detach()-base).abs().max()))
                q=tape['qleaf'].detach();k=tape['kleaf'].detach();qd,kd=directions(qg.detach(),kg.detach())
                @torch.no_grad()
                def evaluate(dose):
                    with capture(mod,head,injection=(q+dose*q.norm()*qd,k+dose*k.norm(dim=-1,keepdim=True)*kd)):
                        logits=model(input_ids=ids,use_cache=False).logits[0].float()
                    guards_ok=[bool(logits[p].argmax()==a) for p,a in guards]
                    return {'dose':dose,'margin_gain':float((logits[-1,target]-logits[-1,rival])-base_margin),
                       'target_tv':float((logits[-1].double().softmax(-1)-base_prob).abs().sum()/2),
                       'target_correct':bool(logits[-1].argmax()==target),'guards_correct':guards_ok,
                       'guards_preserved':all(guards_ok),
                       'guard_tvs':[float((logits[p].double().softmax(-1)-bp).abs().sum()/2) for (p,_),bp in zip(guards,guard_probs,strict=True)]}
                sham=evaluate(0.);max_sham_gap=max(max_sham_gap,sham['target_tv'],*sham['guard_tvs'],abs(sham['margin_gain']))
                samples=[evaluate(dose) for dose in DOSES]
                target_only=pick(samples,False);guarded=pick(samples,True)
                rows.append({'case':case,'layer':layer,'head':head,'samples':samples,
                    'target_only_index':target_only,'guarded_index':guarded,
                    'target_only_evaluations':len(samples) if target_only is None else target_only+1,
                    'guarded_evaluations':len(samples) if guarded is None else guarded+1})
            print(f'Completed case {case}, layer {layer}',flush=True)
    if max(max_grad_gap,max_sham_gap)>PARITY:raise RuntimeError('gradient or no-op parity failed')
    return {'checkpoint':str(checkpoint),'torch':torch.__version__,'transformers':transformers.__version__,
      'model_dtype':str(next(model.parameters()).dtype),'device':'cpu','guard_prefixes':[GUARD1,GUARD2],
      'doses':DOSES,'minimum_target_gain':GAIN,'target_tv_limit':TV_LIMIT,'parity_tolerance':PARITY,
      'max_gradient_forward_gap':max_grad_gap,'max_sham_gap':max_sham_gap,
      'source_sha256':sha256(Path(__file__).read_bytes()).hexdigest(),
      'gradient_source_sha256':sha256(Path(__file__).with_name('bench_qwen2_attention_gradient_edits.py').read_bytes()).hexdigest(),
      'cases':cases,'rows':rows}

if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('checkpoint',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(run(a.checkpoint),indent=2,allow_nan=False)+'\n',encoding='utf8')
