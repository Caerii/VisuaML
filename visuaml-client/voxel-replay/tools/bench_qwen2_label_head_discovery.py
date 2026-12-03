"""Discover and hold out attention-head transplants for a label effect."""
from argparse import ArgumentParser
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import torch
import transformers
from transformers import AutoTokenizer,Qwen2ForCausalLM
from transformers.models.qwen2 import modeling_qwen2

LAYERS=(4,6,8,10,12,14,16,18);HEAD_COUNT=14;DISCOVERY=(8,9,10,11);HELDOUT=(12,13,14,15);TOL=1e-4

@contextmanager
def attention_tape(modules,donors=None,patch_rows=None):
    original=modeling_qwen2.eager_attention_forward;record={}
    def wrapped(module,q,k,v,mask,*args,**kwargs):
        result,p=original(module,q,k,v,mask,*args,**kwargs)
        if module not in modules:return result,p
        layer=modules[module]
        if donors is not None and patch_rows is not None and layer in patch_rows:
            result=result.clone()
            for row,heads in patch_rows[layer].items():
                for head in heads:result[row,-1,head]=donors[layer][0,-1,head]
        record[layer]=result.detach().clone()
        return result,p
    modeling_qwen2.eager_attention_forward=wrapped
    try:yield record
    finally:modeling_qwen2.eager_attention_forward=original


def select_top_distinct_layers(scores,count=3):
    ordered=sorted(scores,key=lambda x:(-x['mean_fraction'],x['layer'],x['head']))
    selected=[];layers=set()
    for item in ordered:
        if item['layer'] not in layers:
            selected.append(item);layers.add(item['layer'])
            if len(selected)==count:break
    return selected


def run(checkpoint,prior_path):
    torch.set_num_threads(2);prior=json.loads(prior_path.read_text(encoding='utf8'))
    model=Qwen2ForCausalLM.from_pretrained(checkpoint,local_files_only=True,attn_implementation='eager',dtype=torch.float32).eval()
    tokenizer=AutoTokenizer.from_pretrained(checkpoint,local_files_only=True)
    modules={model.model.layers[i].self_attn:i for i in LAYERS}
    prior_rows={(r['case'],r['label']):r for r in prior['rows'] if r['split']=='fresh'}
    cases={};max_sham_gap=0.;max_prior_gap=0.
    with torch.no_grad():
        for ci in DISCOVERY+HELDOUT:
            code=prior_rows[(ci,'code')];color=prior_rows[(ci,'color')]
            ids=torch.tensor([code['input_ids']]);donor_ids=torch.tensor([color['input_ids']])
            if ids.shape!=donor_ids.shape or int((ids!=donor_ids).sum())!=1:raise RuntimeError('prompts not single-token aligned')
            with attention_tape(modules) as donor:
                donor_logits=model(input_ids=donor_ids,use_cache=False,logits_to_keep=1).logits[0,-1].float()
            with attention_tape(modules) as own:
                clean=model(input_ids=ids,use_cache=False,logits_to_keep=1).logits[0,-1].float()
            if int(clean.argmax())!=code['generated_ids'][0] or int(donor_logits.argmax())!=color['generated_ids'][0]:
                raise RuntimeError('prior first tokens failed to reproduce')
            answer=tokenizer(' '+code['current'],add_special_tokens=False).input_ids
            if len(answer)!=1:raise ValueError('expected one target token')
            target=answer[0];rival=int(clean.argmax());clean_margin=float(clean[target]-clean[rival]);donor_margin=float(donor_logits[target]-donor_logits[rival]);gap=donor_margin-clean_margin
            if abs(gap)<1e-5:raise RuntimeError('zero donor contrast; no normalized selection')
            cases[ci]={'ids':ids,'donor':donor,'own':own,'clean':clean,'target':target,'rival':rival,
              'clean_margin':clean_margin,'donor_margin':donor_margin,'gap':gap}
        accum={(l,h):[] for l in LAYERS for h in range(HEAD_COUNT)};discovery_rows=[]
        for ci in DISCOVERY:
            c=cases[ci]
            for layer in LAYERS:
                batch=c['ids'].repeat(HEAD_COUNT+1,1)
                patches={layer:{h:[h] for h in range(HEAD_COUNT)}}
                with attention_tape(modules,c['donor'],patches):
                    logits=model(input_ids=batch,use_cache=False,logits_to_keep=1).logits[:,-1].float()
                max_sham_gap=max(max_sham_gap,float((logits[-1]-c['clean']).abs().max()))
                for head in range(HEAD_COUNT):
                    margin=float(logits[head,c['target']]-logits[head,c['rival']]);fraction=(margin-c['clean_margin'])/c['gap']
                    accum[(layer,head)].append(fraction)
                    discovery_rows.append({'case':ci,'layer':layer,'head':head,'fraction':fraction,'margin':margin})
            print(f'Scanned discovery case {ci}',flush=True)
        scores=[{'layer':l,'head':h,'mean_fraction':sum(values)/len(values)} for (l,h),values in accum.items()]
        selected=select_top_distinct_layers(scores)
        controls=[{'layer':r['layer'],'head':(r['head']+7)%HEAD_COUNT} for r in selected]
        heldout_rows=[]
        for ci in HELDOUT:
            c=cases[ci];arms={}
            for name,selection in (('selected',selected),('control',controls)):
                patches={r['layer']:{0:[r['head']]} for r in selection}
                with attention_tape(modules,c['donor'],patches):
                    logits=model(input_ids=c['ids'],use_cache=False,logits_to_keep=1).logits[0,-1].float()
                margin=float(logits[c['target']]-logits[c['rival']])
                arms[name]={'margin':margin,'fraction':(margin-c['clean_margin'])/c['gap'],
                  'target_greedy':bool(logits.argmax()==c['target']),'greedy_id':int(logits.argmax())}
            heldout_rows.append({'case':ci,'clean_margin':c['clean_margin'],'donor_margin':c['donor_margin'],'arms':arms})
            print(f'Completed held-out case {ci}',flush=True)
    if max_sham_gap>TOL:raise RuntimeError(f'batched no-op parity failed: {max_sham_gap}')
    return {'checkpoint':str(checkpoint),'torch':torch.__version__,'transformers':transformers.__version__,
      'model_dtype':str(next(model.parameters()).dtype),'device':'cpu','layers':LAYERS,'head_count':HEAD_COUNT,
      'discovery_cases':DISCOVERY,'heldout_cases':HELDOUT,'selection':selected,'control':controls,
      'max_batched_sham_gap':max_sham_gap,'tolerance':TOL,'discovery_scores':scores,
      'discovery_rows':discovery_rows,'heldout_rows':heldout_rows,
      'prior_sha256':sha256(prior_path.read_bytes()).hexdigest(),
      'source_sha256':sha256(Path(__file__).read_bytes()).hexdigest()}

if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('checkpoint',type=Path);p.add_argument('prior',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(run(a.checkpoint,a.prior),indent=2,allow_nan=False)+'\n',encoding='utf8')
