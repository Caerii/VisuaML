"""Decompose a Qwen attention read into routing and stored-value changes."""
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


def terms(p0,p1,v0,v1):
    routing=(p1-p0).unsqueeze(-1)*(v1+v0)*.5
    value=(p1+p0).unsqueeze(-1)*(v1-v0)*.5
    return routing,value

@contextmanager
def capture(watched,head,replacement=None):
    original=modeling_qwen2.eager_attention_forward;log={}
    def wrapper(module,q,k,v,mask,*args,**kwargs):
        result,p=original(module,q,k,v,mask,*args,**kwargs)
        if module is not watched:return result,p
        kv=head//module.num_key_value_groups
        log.update(probability=p[0,head,-1].detach().clone(),values=v[0,kv].detach().clone(),read=result[0,-1,head].detach().clone())
        if replacement is not None:
            result=result.clone();result[0,-1,head]=replacement.to(result)
        return result,p
    modeling_qwen2.eager_attention_forward=wrapper
    try:yield log
    finally:modeling_qwen2.eager_attention_forward=original

@torch.no_grad()
def run(checkpoint,prior_path):
    torch.set_num_threads(2);prior=json.loads(prior_path.read_text(encoding='utf8'))
    model=Qwen2ForCausalLM.from_pretrained(checkpoint,local_files_only=True,attn_implementation='eager',dtype=torch.float32).eval()
    tokenizer=AutoTokenizer.from_pretrained(checkpoint,local_files_only=True);module=model.model.layers[LAYER].self_attn
    rows=[];max_replay=max_decomposition=max_full_patch=max_corrected_patch=max_correction=max_sham=max_prefix_values=0.
    for item in prior['rows']:
        ids={ctx:tokenizer(item['prompts'][ctx],return_tensors='pt',add_special_tokens=False).input_ids for ctx in ('code','color')}
        difference=(ids['code'][0]!=ids['color'][0]).nonzero().flatten().tolist()
        if len(difference)!=1:raise RuntimeError('prompts are not aligned at one label')
        label=difference[0];states={};native={}
        for ctx in ('code','color'):
            with capture(module,HEAD) as state:
                native[ctx]=model(input_ids=ids[ctx],use_cache=False,logits_to_keep=1).logits[0,-1].float()
            states[ctx]=state
        target=item['target_id'];rival=item['code_top_id'];gap=item['donor_gap']
        if not item['eligible']:raise RuntimeError('prior eligible set changed')
        baseline=float(native['code'][target]-native['code'][rival]);donor=float(native['color'][target]-native['color'][rival])
        max_replay=max(max_replay,abs(baseline-item['code_margin']),abs(donor-item['color_margin']))
        a=states['code'];b=states['color']
        r,v=terms(a['probability'].double(),b['probability'].double(),a['values'].double(),b['values'].double())
        summed=r.sum(0)+v.sum(0)
        max_decomposition=max(max_decomposition,float((summed-(b['read']-a['read']).double()).abs().max()))
        max_prefix_values=max(max_prefix_values,float((b['values'][:label]-a['values'][:label]).abs().max()))
        groups={'prefix':slice(0,label),'label':slice(label,label+1),'suffix':slice(label+1,None)}
        vectors={f'{name}_{group}':tensor[sl].sum(0) for name,tensor in (('routing',r),('value',v)) for group,sl in groups.items()}
        residual=b['read'].double()-a['read'].double()-summed
        max_correction=max(max_correction,float(residual.abs().max()))
        vectors['full']=b['read'].double()-a['read'].double();vectors['sum_components']=summed
        vectors['sum_plus_numerical_residual']=summed+residual;vectors['self']=torch.zeros_like(summed)
        arms={};patched_logits={}
        for name,delta in vectors.items():
            replacement=a['read'].double()+delta
            with capture(module,HEAD,replacement):
                logits=model(input_ids=ids['code'],use_cache=False,logits_to_keep=1).logits[0,-1].float()
            patched_logits[name]=logits
            margin=float(logits[target]-logits[rival])
            arms[name]={'margin':margin,'fraction':(margin-baseline)/gap,
                        'target_greedy':bool(logits.argmax()==target),'delta_norm':float(delta.norm())}
        max_full_patch=max(max_full_patch,float((patched_logits['full']-patched_logits['sum_components']).abs().max()))
        max_corrected_patch=max(max_corrected_patch,float((patched_logits['full']-patched_logits['sum_plus_numerical_residual']).abs().max()))
        max_sham=max(max_sham,float((patched_logits['self']-native['code']).abs().max()))
        rows.append({'case':item['case'],'label_position':label,'sequence_length':ids['code'].shape[-1],
          'code_margin':baseline,'color_margin':donor,'gap':gap,'arms':arms})
        print(f'Completed head-read decomposition {item["case"]+1}/8',flush=True)
    print(f'Checks: replay={max_replay:.9g}, decomposition={max_decomposition:.9g}, full_patch={max_full_patch:.9g}, sham={max_sham:.9g}, prefix={max_prefix_values:.9g}',flush=True)
    if max(max_replay,max_decomposition,max_corrected_patch,max_sham,max_prefix_values)>TOL:
        raise RuntimeError('replay, decomposition, prefix-causality or patch check failed')
    return {'checkpoint':str(checkpoint),'torch':torch.__version__,'transformers':transformers.__version__,
      'device':'cpu','model_dtype':str(next(model.parameters()).dtype),'layer':LAYER,'head':HEAD,
      'max_prior_replay_gap':max_replay,'max_read_decomposition_error':max_decomposition,
      'max_prefix_value_gap':max_prefix_values,'max_full_patch_gap':max_full_patch,
      'max_corrected_patch_gap':max_corrected_patch,'max_numerical_residual':max_correction,'max_sham_gap':max_sham,
      'prior_sha256':sha256(prior_path.read_bytes()).hexdigest(),
      'source_sha256':sha256(Path(__file__).read_bytes()).hexdigest(),'rows':rows}

if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('checkpoint',type=Path);p.add_argument('prior',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(run(a.checkpoint,a.prior),indent=2,allow_nan=False)+'\n',encoding='utf8')
