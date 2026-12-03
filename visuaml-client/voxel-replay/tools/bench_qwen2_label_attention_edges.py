"""Ablate final-position attention edges to a task label in selected Qwen heads."""
from argparse import ArgumentParser
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import torch
import transformers
from transformers import AutoTokenizer,Qwen2ForCausalLM
from transformers.models.qwen2 import modeling_qwen2

@contextmanager
def edge_intervention(modules,selection,position):
    original=modeling_qwen2.eager_attention_forward;log={'edges':[],'max_formula_error':0.}
    by_layer={int(x['layer']):int(x['head']) for x in selection}
    def wrapper(module,q,k,v,mask,*args,**kwargs):
        result,p=original(module,q,k,v,mask,*args,**kwargs)
        if module not in modules:return result,p
        layer=modules[module]
        if layer not in by_layer:return result,p
        head=by_layer[layer];kv=head//module.num_key_value_groups
        weights=p[0,head,-1].clone();weight=float(weights[position]);denom=1.-weight
        if denom<1e-5:raise RuntimeError('edge holds essentially all attention mass')
        weights[position]=0.;weights=weights/weights.sum()
        replacement=weights@v[0,kv]
        formula=(result[0,-1,head]-weight*v[0,kv,position])/denom
        log['max_formula_error']=max(log['max_formula_error'],float((replacement-formula).abs().max()))
        result=result.clone();result[0,-1,head]=replacement
        log['edges'].append({'layer':layer,'head':head,'removed_probability':weight})
        return result,p
    modeling_qwen2.eager_attention_forward=wrapper
    try:yield log
    finally:modeling_qwen2.eager_attention_forward=original

@torch.no_grad()
def run(checkpoint,transfer_path,selection_path):
    torch.set_num_threads(2);transfer=json.loads(transfer_path.read_text(encoding='utf8'))
    selection=json.loads(selection_path.read_text(encoding='utf8'));selected=selection['selection'];control=selection['control']
    model=Qwen2ForCausalLM.from_pretrained(checkpoint,local_files_only=True,attn_implementation='eager',dtype=torch.float32).eval()
    tokenizer=AutoTokenizer.from_pretrained(checkpoint,local_files_only=True)
    modules={model.model.layers[x['layer']].self_attn:x['layer'] for x in selected}
    rows=[];max_replay=max_formula=0.
    for prior in transfer['rows']:
        ids={name:tokenizer(prior['prompts'][name],return_tensors='pt',add_special_tokens=False).input_ids for name in ('code','color')}
        if ids['code'].shape!=ids['color'].shape:raise RuntimeError('input shape changed')
        diff=(ids['code'][0]!=ids['color'][0]).nonzero().flatten().tolist()
        if len(diff)!=1 or diff[0]==0:raise RuntimeError('expected one label token with neighbor')
        label_pos=diff[0];target=prior['target_id'];rival=prior['code_top_id']
        baseline={name:model(input_ids=ids[name],use_cache=False,logits_to_keep=1).logits[0,-1].float() for name in ('code','color')}
        margins={name:float(logits[target]-logits[rival]) for name,logits in baseline.items()}
        max_replay=max(max_replay,abs(margins['code']-prior['code_margin']),abs(margins['color']-prior['color_margin']))
        gap=margins['color']-margins['code'];eligible=prior['eligible']
        results={}
        for context in ('code','color'):
            for arm,heads,pos in (('selected_label',selected,label_pos),('control_label',control,label_pos),('selected_neighbor',selected,label_pos-1)):
                with edge_intervention(modules,heads,pos) as log:
                    logits=model(input_ids=ids[context],use_cache=False,logits_to_keep=1).logits[0,-1].float()
                max_formula=max(max_formula,log['max_formula_error'])
                value=float(logits[target]-logits[rival])
                results[context+'_'+arm]={'margin':value,'change_from_native':value-margins[context],
                  'normalized_removal':None if not eligible else (margins[context]-value)/gap,
                  'target_greedy':bool(logits.argmax()==target),'edges':log['edges']}
        rows.append({'case':prior['case'],'eligible':eligible,'label_position':label_pos,'target_id':target,'rival_id':rival,
          'code_margin':margins['code'],'color_margin':margins['color'],'gap':gap,'arms':results})
        print(f'Completed edge test {prior["case"]+1}/{len(transfer["rows"])}',flush=True)
    if max_replay>1e-5 or max_formula>1e-5:raise RuntimeError('prior replay or edge formula mismatch')
    return {'checkpoint':str(checkpoint),'torch':torch.__version__,'transformers':transformers.__version__,
      'model_dtype':str(next(model.parameters()).dtype),'device':'cpu','selection':selected,'control':control,
      'max_prior_margin_gap':max_replay,'max_edge_formula_gap':max_formula,
      'transfer_sha256':sha256(transfer_path.read_bytes()).hexdigest(),'selection_sha256':sha256(selection_path.read_bytes()).hexdigest(),
      'source_sha256':sha256(Path(__file__).read_bytes()).hexdigest(),'rows':rows}

if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('checkpoint',type=Path);p.add_argument('transfer',type=Path);p.add_argument('selection',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(run(a.checkpoint,a.transfer,a.selection),indent=2,allow_nan=False)+'\n',encoding='utf8')
