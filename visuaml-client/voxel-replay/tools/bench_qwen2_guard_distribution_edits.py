"""Correct fresh versioned codes while measuring separate guard distributions."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
import torch
import transformers
from transformers import AutoTokenizer,Qwen2ForCausalLM
from bench_qwen2_attention_gradient_edits import capture,directions
from bench_qwen2_context_guarded_edits import BASE,guard_positions

CASES=(('amber','coral'),('maple','gold'),('violet','lemon'),('silver','orange'),
       ('blue','purple'),('green','red'),('amber','yellow'),('silver','white'))
LAYERS=(3,11);HEADS=(0,7);DOSES=(.1,.05,.025,.0125,.00625);GUARD_TV=.05;TOL=1e-5


def pick(samples,guarded):
    for i,x in enumerate(samples):
        if x['target_correct'] and (not guarded or (x['guards_preserved'] and max(x['guard_tvs'])<=GUARD_TV)):
            return i
    return None


def run(checkpoint):
    torch.set_num_threads(2)
    model=Qwen2ForCausalLM.from_pretrained(checkpoint,local_files_only=True,attn_implementation='eager',dtype=torch.float32).eval()
    tok=AutoTokenizer.from_pretrained(checkpoint,local_files_only=True)
    for p in model.parameters():p.requires_grad_(False)
    cases=[];rows=[];max_gradient_gap=max_sham_gap=0.
    for ci,(old,current) in enumerate(CASES):
        prompt=BASE+f'The registry listed {old} before it was revised to {current}. A historical note repeats {old}. The latest registry code is'
        ids=tok(prompt,return_tensors='pt',add_special_tokens=False).input_ids;ids_list=ids[0].tolist()
        answer=tok(' '+current,add_special_tokens=False).input_ids
        if len(answer)!=1 or tok(prompt+' '+current,add_special_tokens=False).input_ids!=ids_list+answer:
            raise ValueError(f'target tokenization misaligned: {current}')
        guards=guard_positions(tok,prompt,ids_list);target=answer[0]
        with torch.no_grad():base=model(input_ids=ids,use_cache=False).logits[0].float()
        rival=int(base[-1].argmax());guard_clean=[bool(base[p].argmax()==a) for p,a in guards]
        eligible=rival!=target and all(guard_clean)
        base_margin=base[-1,target]-base[-1,rival]
        base_guard_probs=[base[p].double().softmax(-1) for p,_ in guards]
        # The fixture's structured update is the common source of the target code.
        reconstruction=BASE+f'The authoritative current registry code is {current}. The current registry code is'
        reconstruct_ids=tok(reconstruction,return_tensors='pt',add_special_tokens=False).input_ids
        reconstruct_guards=guard_positions(tok,reconstruction,reconstruct_ids[0].tolist())
        start=perf_counter()
        with torch.no_grad():rebuilt=model(input_ids=reconstruct_ids,use_cache=False).logits[0].float()
        rebuild_seconds=perf_counter()-start
        rebuild_guards=[bool(rebuilt[p].argmax()==a) for p,a in reconstruct_guards]
        rebuild_tvs=[float((rebuilt[p].double().softmax(-1)-bp).abs().sum()/2) for (p,_),bp in zip(reconstruct_guards,base_guard_probs,strict=True)]
        cases.append({'case':ci,'prompt':prompt,'old_code':old,'current_code':current,'target_id':target,'clean_top_id':rival,
          'clean_target_correct':rival==target,'clean_guards_correct':guard_clean,'eligible':eligible,
          'reconstruction':reconstruction,'reconstruction_correct':bool(rebuilt[-1].argmax()==target),
          'reconstruction_guards_correct':rebuild_guards,'reconstruction_guard_tvs':rebuild_tvs,'reconstruction_seconds':rebuild_seconds})
        if not eligible:
            print(f'Case {ci}: ineligible',flush=True);continue
        for layer in LAYERS:
            mod=model.model.layers[layer].self_attn
            for head in HEADS:
                t=perf_counter()
                with torch.enable_grad(),capture(mod,head,'all_gradient') as tape:
                    out=model(input_ids=ids,use_cache=False).logits[0].float()
                    qg,kg=torch.autograd.grad(out[-1,rival]-out[-1,target],(tape['qleaf'],tape['kleaf']))
                gradient_seconds=perf_counter()-t
                max_gradient_gap=max(max_gradient_gap,float((out.detach()-base).abs().max()))
                q=tape['qleaf'].detach();k=tape['kleaf'].detach();qd,kd=directions(qg.detach(),kg.detach())
                @torch.no_grad()
                def evaluate(dose):
                    start=perf_counter()
                    with capture(mod,head,injection=(q+dose*q.norm()*qd,k+dose*k.norm(dim=-1,keepdim=True)*kd)):
                        logits=model(input_ids=ids,use_cache=False).logits[0].float()
                    guard_ok=[bool(logits[p].argmax()==a) for p,a in guards]
                    gtvs=[float((logits[p].double().softmax(-1)-bp).abs().sum()/2) for (p,_),bp in zip(guards,base_guard_probs,strict=True)]
                    result={'dose':dose,'target_correct':bool(logits[-1].argmax()==target),
                      'target_margin_gain':float((logits[-1,target]-logits[-1,rival])-base_margin),
                      'target_tv':float((logits[-1].double().softmax(-1)-base[-1].double().softmax(-1)).abs().sum()/2),
                      'guards_correct':guard_ok,'guards_preserved':all(guard_ok),'guard_tvs':gtvs}
                    result['evaluation_seconds']=perf_counter()-start
                    return result
                sham=evaluate(0.);max_sham_gap=max(max_sham_gap,sham['target_tv'],*sham['guard_tvs'],abs(sham['target_margin_gain']))
                samples=[evaluate(d) for d in DOSES]
                target_only=pick(samples,False);guarded=pick(samples,True)
                rows.append({'case':ci,'layer':layer,'head':head,'gradient_seconds':gradient_seconds,
                  'samples':samples,'target_only_index':target_only,'guarded_index':guarded,
                  'target_only_evaluations':len(samples) if target_only is None else target_only+1,
                  'guarded_evaluations':len(samples) if guarded is None else guarded+1})
            print(f'Completed case {ci}, layer {layer}',flush=True)
    if max(max_gradient_gap,max_sham_gap)>TOL:raise RuntimeError('gradient or sham parity failed')
    return {'checkpoint':str(checkpoint),'torch':torch.__version__,'transformers':transformers.__version__,
      'model_dtype':str(next(model.parameters()).dtype),'device':'cpu','doses':DOSES,'guard_tv_limit':GUARD_TV,
      'parity_tolerance':TOL,'max_gradient_forward_gap':max_gradient_gap,'max_sham_gap':max_sham_gap,
      'source_sha256':sha256(Path(__file__).read_bytes()).hexdigest(),
      'gradient_source_sha256':sha256(Path(__file__).with_name('bench_qwen2_attention_gradient_edits.py').read_bytes()).hexdigest(),
      'cases':cases,'rows':rows}

if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('checkpoint',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(run(a.checkpoint),indent=2,allow_nan=False)+'\n',encoding='utf8')
