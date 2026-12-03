"""Trace label effects by restoring Qwen residual positions at block boundaries."""
from argparse import ArgumentParser
from contextlib import ExitStack,contextmanager
from hashlib import sha256
import json
from pathlib import Path
import torch
import transformers
from transformers import AutoTokenizer,Qwen2ForCausalLM

BOUNDARIES=(0,6,12,18,24);TOL=1e-5


def patch_hidden(hidden,donor,position,kind):
    result=hidden.clone()
    if kind=='label':result[:,position]=donor[:,position]
    elif kind=='suffix':result[:,position:]=donor[:,position:]
    elif kind=='earlier':result[:,0]=donor[:,0]
    else:raise ValueError('unknown patch kind')
    return result


@contextmanager
def tape(modules):
    saved={}
    with ExitStack() as stack:
        for index,module in modules.items():
            def store(_module,args,index=index):saved[index]=args[0].detach().clone()
            hook=module.register_forward_pre_hook(store);stack.callback(hook.remove)
        yield saved


@contextmanager
def patch(module,donor,position,kind):
    def hook(_module,args):return (patch_hidden(args[0],donor,position,kind),)+args[1:]
    handle=module.register_forward_pre_hook(hook)
    try:yield
    finally:handle.remove()


@torch.no_grad()
def run(checkpoint,prior_path):
    torch.set_num_threads(2);prior=json.loads(prior_path.read_text(encoding='utf8'))
    model=Qwen2ForCausalLM.from_pretrained(checkpoint,local_files_only=True,attn_implementation='eager',dtype=torch.float32).eval()
    tokenizer=AutoTokenizer.from_pretrained(checkpoint,local_files_only=True)
    modules={i:(model.model.layers[i] if i<24 else model.model.norm) for i in BOUNDARIES}
    input_rows={(r['case'],r['label']):r for r in prior['rows'] if r['split']=='fresh'}
    results=[];max_prefix_gap=max_self_gap=max_suffix_gap=max_initial_gap=0.
    for ci in range(8,16):
        code=input_rows[(ci,'code')];color=input_rows[(ci,'color')]
        ids_code=torch.tensor([code['input_ids']]);ids_color=torch.tensor([color['input_ids']])
        if ids_code.shape!=ids_color.shape:raise RuntimeError('label token lengths differ')
        diff=(ids_code[0]!=ids_color[0]).nonzero().flatten().tolist()
        if len(diff)!=1:raise RuntimeError(f'expected one differing token: {diff}')
        pos=diff[0]
        with tape(modules) as code_hidden:code_logits=model(input_ids=ids_code,use_cache=False).logits[0,-1].float()
        with tape(modules) as color_hidden:color_logits=model(input_ids=ids_color,use_cache=False).logits[0,-1].float()
        if int(code_logits.argmax())!=code['generated_ids'][0] or int(color_logits.argmax())!=color['generated_ids'][0]:
            raise RuntimeError('prior first token did not reproduce')
        target_ids=tokenizer(' '+code['current'],add_special_tokens=False).input_ids
        if len(target_ids)!=1:raise ValueError('target value must be one token')
        target=target_ids[0];rival=int(code_logits.argmax())
        if target==rival:raise RuntimeError('target already equals code winner')
        code_margin=float(code_logits[target]-code_logits[rival]);color_margin=float(color_logits[target]-color_logits[rival])
        for boundary in BOUNDARIES:
            original=code_hidden[boundary];donor=color_hidden[boundary]
            prefix_gap=float((original[:,:pos]-donor[:,:pos]).abs().max()) if pos else 0.
            max_prefix_gap=max(max_prefix_gap,prefix_gap)
            arm={}
            for name,reference,kind in (('label',donor,'label'),('suffix',donor,'suffix'),('earlier',donor,'earlier'),('self',original,'label')):
                with patch(modules[boundary],reference,pos,kind):
                    logits=model(input_ids=ids_code,use_cache=False).logits[0,-1].float()
                if name=='suffix':max_suffix_gap=max(max_suffix_gap,float((logits-color_logits).abs().max()))
                if name in ('self','earlier'):max_self_gap=max(max_self_gap,float((logits-code_logits).abs().max()))
                if name=='label' and boundary==0:max_initial_gap=max(max_initial_gap,float((logits-color_logits).abs().max()))
                arm[name]={'target_minus_code_top':float(logits[target]-logits[rival]),
                  'target_greedy':bool(logits.argmax()==target),'greedy_id':int(logits.argmax()),
                  'greedy_text':tokenizer.decode([int(logits.argmax())])}
            results.append({'case':ci,'boundary':boundary,'label_position':pos,'target_id':target,'code_top_id':rival,
              'clean_code_margin':code_margin,'clean_color_margin':color_margin,'prefix_gap':prefix_gap,'arms':arm})
        print(f'Completed fresh case {ci-7}/8',flush=True)
    if max(max_prefix_gap,max_self_gap,max_suffix_gap,max_initial_gap)>TOL:
        raise RuntimeError('causal prefix, sham, suffix, or input patch parity failed')
    return {'checkpoint':str(checkpoint),'torch':torch.__version__,'transformers':transformers.__version__,
      'model_dtype':str(next(model.parameters()).dtype),'device':'cpu','boundaries':BOUNDARIES,'tolerance':TOL,
      'prior_sha256':sha256(prior_path.read_bytes()).hexdigest(),
      'source_sha256':sha256(Path(__file__).read_bytes()).hexdigest(),
      'max_prefix_gap':max_prefix_gap,'max_sham_gap':max_self_gap,'max_suffix_gap':max_suffix_gap,
      'max_input_label_gap':max_initial_gap,'rows':results}

if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('checkpoint',type=Path);p.add_argument('prior',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(run(a.checkpoint,a.prior),indent=2,allow_nan=False)+'\n',encoding='utf8')
