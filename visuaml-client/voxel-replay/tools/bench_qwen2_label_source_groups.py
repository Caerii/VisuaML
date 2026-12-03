"""Trace which source positions a late Qwen query reweights."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import torch
import transformers
from transformers import AutoTokenizer,Qwen2ForCausalLM
from bench_qwen2_label_query_key import capture,LAYER,HEAD


def source_groups(ids,old_id,current_id):
    old=[i for i,x in enumerate(ids) if x==old_id]
    current=[i for i,x in enumerate(ids) if x==current_id]
    if len(old)!=2 or len(current)!=1:raise ValueError('expected two old-token and one current-token occurrences')
    selected=set(old+current)
    return {'old':old,'current':current,'other':[i for i in range(len(ids)) if i not in selected]}


def mass(probability,positions):return float(probability[positions].sum())

@torch.no_grad()
def run(checkpoint,prior_path):
    torch.set_num_threads(2);prior=json.loads(prior_path.read_text(encoding='utf8'))
    model=Qwen2ForCausalLM.from_pretrained(checkpoint,local_files_only=True,attn_implementation='eager',dtype=torch.float32).eval()
    tokenizer=AutoTokenizer.from_pretrained(checkpoint,local_files_only=True);module=model.model.layers[LAYER].self_attn
    rows=[];max_replay=max_sum=max_sham=0.
    for item in prior['rows']:
        ids={ctx:tokenizer(item['prompts'][ctx],return_tensors='pt',add_special_tokens=False).input_ids for ctx in ('code','color')}
        if ids['code'].shape!=ids['color'].shape or int((ids['code']!=ids['color']).sum())!=1:raise RuntimeError('label alignment changed')
        old_ids=tokenizer(' '+item['old'],add_special_tokens=False).input_ids
        current_ids=tokenizer(' '+item['current'],add_special_tokens=False).input_ids
        if len(old_ids)!=1 or len(current_ids)!=1 or old_ids==current_ids:raise ValueError('values need distinct single tokens')
        groups=source_groups(ids['code'][0].tolist(),old_ids[0],current_ids[0])
        states={};native={}
        for ctx in ('code','color'):
            with capture(module,HEAD) as state:
                native[ctx]=model(input_ids=ids[ctx],use_cache=False,logits_to_keep=1).logits[0,-1].float()
            states[ctx]=state
        a=states['code'];b=states['color'];target=item['target_id'];rival=item['code_top_id'];gap=item['donor_gap']
        if not item['eligible']:raise RuntimeError('prior eligibility changed')
        clean=float(native['code'][target]-native['code'][rival]);donor=float(native['color'][target]-native['color'][rival])
        max_replay=max(max_replay,abs(clean-item['code_margin']),abs(donor-item['color_margin']))
        with capture(module,HEAD,query_override=b['query']) as query_state:
            query_logits=model(input_ids=ids['code'],use_cache=False,logits_to_keep=1).logits[0,-1].float()
        mean_values=(a['values'].double()+b['values'].double())/2
        routing=(b['probability'].double()-a['probability'].double()).unsqueeze(-1)*mean_values
        components={name:routing[pos].sum(0) for name,pos in groups.items()}
        max_sum=max(max_sum,float((sum(components.values())-routing.sum(0)).abs().max()))
        components['all']=routing.sum(0);components['self']=torch.zeros_like(routing[0])
        arms={}
        for name,delta in components.items():
            with capture(module,HEAD,read_override=a['read'].double()+delta):
                logits=model(input_ids=ids['code'],use_cache=False,logits_to_keep=1).logits[0,-1].float()
            if name=='self':max_sham=max(max_sham,float((logits-native['code']).abs().max()))
            margin=float(logits[target]-logits[rival])
            arms[name]={'margin':margin,'fraction':(margin-clean)/gap,'delta_norm':float(delta.norm())}
        attention={}
        for name,state in (('code',a),('color',b),('query_swap',query_state)):
            p=state['probability'].double();curr=p[groups['current'][0]];oldlast=p[groups['old'][-1]]
            attention[name]={'mass':{group:mass(p,pos) for group,pos in groups.items()},
                'current_vs_last_old_log_odds':float(curr.clamp_min(1e-30).log()-oldlast.clamp_min(1e-30).log())}
        rows.append({'case':item['case'],'old':item['old'],'current':item['current'],'source_positions':groups,
          'code_margin':clean,'color_margin':donor,'gap':gap,'attention':attention,'arms':arms,
          'query_swap_margin':float(query_logits[target]-query_logits[rival])})
        print(f'Completed source grouping {item["case"]+1}/8',flush=True)
    if max(max_replay,max_sum,max_sham)>1e-5:raise RuntimeError('prior replay, source partition or sham failed')
    return {'checkpoint':str(checkpoint),'torch':torch.__version__,'transformers':transformers.__version__,
      'model_dtype':str(next(model.parameters()).dtype),'device':'cpu','layer':LAYER,'head':HEAD,
      'max_prior_margin_gap':max_replay,'max_partition_gap':max_sum,'max_sham_gap':max_sham,
      'prior_sha256':sha256(prior_path.read_bytes()).hexdigest(),
      'source_sha256':sha256(Path(__file__).read_bytes()).hexdigest(),'rows':rows}

if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('checkpoint',type=Path);p.add_argument('prior',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(run(a.checkpoint,a.prior),indent=2,allow_nan=False)+'\n',encoding='utf8')
