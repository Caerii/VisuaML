"""Test frozen label-related heads on new phrasings in both directions."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import torch
import transformers
from transformers import AutoTokenizer,Qwen2ForCausalLM
from bench_qwen2_label_head_discovery import attention_tape
from bench_qwen2_context_guarded_edits import BASE

CASES=(
 ('amber','blue',0),('red','green',0),('gold','purple',1),('silver','yellow',1),
 ('coral','violet',2),('orange','maple',2),('white','lemon',3),('blue','silver',3),
)


def record(old,current,label,style):
    if style==0:return f'The registry used {old} before changing to {current}. An old memo repeats {old}. The current registry {label} is'
    if style==1:return f'The first registry entry said {old}; a later revision replaced it with {current}. The earlier entry said {old}. The latest registry {label} is'
    if style==2:return f'A registry entry was {old}, but its update made it {current}. A historical note still says {old}. The updated registry {label} is'
    if style==3:return f'Initially the registry recorded {old}. It was then changed to {current}; the archive still mentions {old}. The present registry {label} is'
    raise ValueError('unknown template')

@torch.no_grad()
def run(checkpoint,prior_path):
    torch.set_num_threads(2);prior=json.loads(prior_path.read_text(encoding='utf8'))
    selected=prior['selection'];control=prior['control']
    if len(selected)!=3 or len(control)!=3 or {x['layer'] for x in selected}!={x['layer'] for x in control}:
        raise ValueError('invalid frozen head or control selection')
    model=Qwen2ForCausalLM.from_pretrained(checkpoint,local_files_only=True,attn_implementation='eager',dtype=torch.float32).eval()
    tokenizer=AutoTokenizer.from_pretrained(checkpoint,local_files_only=True)
    modules={model.model.layers[i].self_attn:i for i in {x['layer'] for x in selected}}
    rows=[];max_sham=0.
    for ci,(old,current,style) in enumerate(CASES):
        texts={name:BASE+record(old,current,name,style) for name in ('code','color')}
        ids={name:tokenizer(text,return_tensors='pt',add_special_tokens=False).input_ids for name,text in texts.items()}
        if ids['code'].shape!=ids['color'].shape or int((ids['code']!=ids['color']).sum())!=1:
            raise RuntimeError('code/color prompts are not aligned at one token')
        native={};reads={}
        for name in ('code','color'):
            with attention_tape(modules) as captured:
                native[name]=model(input_ids=ids[name],use_cache=False,logits_to_keep=1).logits[0,-1].float()
            reads[name]=captured
        answer=tokenizer(' '+current,add_special_tokens=False).input_ids
        if len(answer)!=1:raise ValueError('expected one-token target')
        target=answer[0];rival=int(native['code'].argmax())
        m0=float(native['code'][target]-native['code'][rival]);m1=float(native['color'][target]-native['color'][rival]);gap=m1-m0
        eligible=target!=rival and gap>.1
        arms={}
        for source,donor in (('code','color'),('color','code')):
            for kind,selection in (('selected',selected),('control',control),('self',selected)):
                data=reads[source] if kind=='self' else reads[donor]
                patches={r['layer']:{0:[r['head']]} for r in selection}
                with attention_tape(modules,data,patches):
                    logits=model(input_ids=ids[source],use_cache=False,logits_to_keep=1).logits[0,-1].float()
                if kind=='self':max_sham=max(max_sham,float((logits-native[source]).abs().max()))
                value=float(logits[target]-logits[rival])
                fraction=None if not eligible else ((value-m0)/gap if source=='code' else (m1-value)/gap)
                arms[source+'_'+kind]={'margin':value,'fraction':fraction,'target_greedy':bool(logits.argmax()==target),
                  'greedy_id':int(logits.argmax())}
        rows.append({'case':ci,'old':old,'current':current,'style':style,'prompts':texts,
          'target_id':target,'code_top_id':rival,'color_top_id':int(native['color'].argmax()),
          'code_margin':m0,'color_margin':m1,'donor_gap':gap,'eligible':eligible,'arms':arms})
        print(f'Completed new phrasing {ci+1}/{len(CASES)}',flush=True)
    if max_sham>1e-5:raise RuntimeError(f'self transplant did not reproduce native: {max_sham}')
    return {'checkpoint':str(checkpoint),'torch':torch.__version__,'transformers':transformers.__version__,
      'model_dtype':str(next(model.parameters()).dtype),'device':'cpu','selection':selected,'control':control,
      'maximum_sham_gap':max_sham,'prior_sha256':sha256(prior_path.read_bytes()).hexdigest(),
      'source_sha256':sha256(Path(__file__).read_bytes()).hexdigest(),'rows':rows}

if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('checkpoint',type=Path);p.add_argument('prior',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(run(a.checkpoint,a.prior),indent=2,allow_nan=False)+'\n',encoding='utf8')
