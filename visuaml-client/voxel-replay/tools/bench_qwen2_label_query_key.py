"""Separate query and key effects on a late Qwen attention read."""
from argparse import ArgumentParser
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import torch
import transformers
from transformers import AutoTokenizer,Qwen2ForCausalLM
from transformers.models.qwen2 import modeling_qwen2

LAYER=18;HEAD=1;TOL=1e-5


def read(q,k,v,scale):
    return (scale*(k@q)).softmax(-1)@v


def query_key_parts(q0,q1,k0,k1,v,scale):
    r00=read(q0,k0,v,scale);r10=read(q1,k0,v,scale)
    r01=read(q0,k1,v,scale);r11=read(q1,k1,v,scale)
    return .5*((r10-r00)+(r11-r01)),.5*((r01-r00)+(r11-r10))

@contextmanager
def capture(watched,head,query_override=None,read_override=None):
    original=modeling_qwen2.eager_attention_forward;log={}
    def wrapper(module,q,k,v,mask,*args,**kwargs):
        if module is not watched:return original(module,q,k,v,mask,*args,**kwargs)
        if query_override is not None:
            q=q.clone();q[0,head,-1]=query_override.to(q)
        result,p=original(module,q,k,v,mask,*args,**kwargs)
        kv=head//module.num_key_value_groups
        log.update(query=q[0,head,-1].detach().clone(),keys=k[0,kv].detach().clone(),
            values=v[0,kv].detach().clone(),probability=p[0,head,-1].detach().clone(),
            read=result[0,-1,head].detach().clone(),scale=float(kwargs.get('scaling',module.scaling)))
        if read_override is not None:
            result=result.clone();result[0,-1,head]=read_override.to(result)
        return result,p
    modeling_qwen2.eager_attention_forward=wrapper
    try:yield log
    finally:modeling_qwen2.eager_attention_forward=original

@torch.no_grad()
def run(checkpoint,prior_path):
    torch.set_num_threads(2);prior=json.loads(prior_path.read_text(encoding='utf8'))
    model=Qwen2ForCausalLM.from_pretrained(checkpoint,local_files_only=True,attn_implementation='eager',dtype=torch.float32).eval()
    tokenizer=AutoTokenizer.from_pretrained(checkpoint,local_files_only=True);module=model.model.layers[LAYER].self_attn
    rows=[];max_replay=max_prefix_keys=max_query_read=max_routing_decomp=max_sham=0.
    for item in prior['rows']:
        ids={ctx:tokenizer(item['prompts'][ctx],return_tensors='pt',add_special_tokens=False).input_ids for ctx in ('code','color')}
        diff=(ids['code'][0]!=ids['color'][0]).nonzero().flatten().tolist()
        if len(diff)!=1 or not item['eligible']:raise RuntimeError('prior prompt alignment or eligibility changed')
        label=diff[0];states={};native={}
        for ctx in ('code','color'):
            with capture(module,HEAD) as states_ctx:
                native[ctx]=model(input_ids=ids[ctx],use_cache=False,logits_to_keep=1).logits[0,-1].float()
            states[ctx]=states_ctx
        a=states['code'];b=states['color'];target=item['target_id'];rival=item['code_top_id'];gap=item['donor_gap']
        baseline=float(native['code'][target]-native['code'][rival]);donor=float(native['color'][target]-native['color'][rival])
        max_replay=max(max_replay,abs(baseline-item['code_margin']),abs(donor-item['color_margin']))
        max_prefix_keys=max(max_prefix_keys,float((a['keys'][:label]-b['keys'][:label]).abs().max()))
        q0,q1=a['query'].double(),b['query'].double();k0,k1=a['keys'].double(),b['keys'].double()
        mean_v=(a['values'].double()+b['values'].double())*.5
        qp,kp=query_key_parts(q0,q1,k0,k1,mean_v,a['scale'])
        route=(b['probability'].double()-a['probability'].double())@mean_v
        max_routing_decomp=max(max_routing_decomp,float((qp+kp-route).abs().max()))
        arms={}
        for name,delta in (('query_component',qp),('key_component',kp),('both_components',qp+kp),('self',torch.zeros_like(qp))):
            with capture(module,HEAD,read_override=a['read'].double()+delta):
                logits=model(input_ids=ids['code'],use_cache=False,logits_to_keep=1).logits[0,-1].float()
            if name=='self':max_sham=max(max_sham,float((logits-native['code']).abs().max()))
            margin=float(logits[target]-logits[rival])
            arms[name]={'margin':margin,'fraction':(margin-baseline)/gap,'target_greedy':bool(logits.argmax()==target),'delta_norm':float(delta.norm())}
        with capture(module,HEAD,query_override=b['query']) as patched:
            logits=model(input_ids=ids['code'],use_cache=False,logits_to_keep=1).logits[0,-1].float()
        expected_read=read(q1,k0,a['values'].double(),a['scale'])
        max_query_read=max(max_query_read,float((patched['read'].double()-expected_read).abs().max()))
        margin=float(logits[target]-logits[rival])
        arms['native_query_swap']={'margin':margin,'fraction':(margin-baseline)/gap,'target_greedy':bool(logits.argmax()==target)}
        rows.append({'case':item['case'],'label_position':label,'code_margin':baseline,'color_margin':donor,'gap':gap,
          'query_delta_norm':float((q1-q0).norm()),'keys_delta_norm':float((k1-k0).norm()),'arms':arms})
        print(f'Completed query/key case {item["case"]+1}/8',flush=True)
    print(f'Checks: replay={max_replay:.9g}, prefix_keys={max_prefix_keys:.9g}, query_read={max_query_read:.9g}, routing={max_routing_decomp:.9g}, sham={max_sham:.9g}',flush=True)
    if max(max_replay,max_prefix_keys,max_query_read,max_routing_decomp,max_sham)>TOL:raise RuntimeError('native replay or decomposition check failed')
    return {'checkpoint':str(checkpoint),'torch':torch.__version__,'transformers':transformers.__version__,
      'device':'cpu','model_dtype':str(next(model.parameters()).dtype),'layer':LAYER,'head':HEAD,
      'max_prior_margin_gap':max_replay,'max_prefix_key_gap':max_prefix_keys,'max_query_read_gap':max_query_read,
      'max_routing_decomposition_gap':max_routing_decomp,'max_sham_gap':max_sham,
      'prior_sha256':sha256(prior_path.read_bytes()).hexdigest(),
      'source_sha256':sha256(Path(__file__).read_bytes()).hexdigest(),'rows':rows}

if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('checkpoint',type=Path);p.add_argument('prior',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(run(a.checkpoint,a.prior),indent=2,allow_nan=False)+'\n',encoding='utf8')
