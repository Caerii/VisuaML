"""Measure factorial interactions among three label-attention edges."""
from argparse import ArgumentParser
from hashlib import sha256
from math import factorial
import json
from pathlib import Path
import torch
import transformers
from transformers import AutoTokenizer,Qwen2ForCausalLM
from bench_qwen2_label_attention_edges import edge_intervention


def shapley(values,n):
    if set(values)!=set(range(1<<n)):raise ValueError('all subsets are required')
    result=[]
    for i in range(n):
        total=0.
        for mask in range(1<<n):
            if mask & (1<<i):continue
            size=mask.bit_count();weight=factorial(size)*factorial(n-size-1)/factorial(n)
            total+=weight*(values[mask|(1<<i)]-values[mask])
        result.append(total)
    return result

@torch.no_grad()
def run(checkpoint,transfer_path,selection_path,edge_path):
    torch.set_num_threads(2)
    transfer=json.loads(transfer_path.read_text(encoding='utf8'))
    selection=json.loads(selection_path.read_text(encoding='utf8'))
    previous=json.loads(edge_path.read_text(encoding='utf8'))
    heads=selection['selection'];prior_rows={r['case']:r for r in previous['rows']}
    if len(heads)!=3:raise ValueError('expected three frozen heads')
    model=Qwen2ForCausalLM.from_pretrained(checkpoint,local_files_only=True,attn_implementation='eager',dtype=torch.float32).eval()
    tokenizer=AutoTokenizer.from_pretrained(checkpoint,local_files_only=True)
    modules={model.model.layers[h['layer']].self_attn:h['layer'] for h in heads}
    rows=[];max_replay=max_formula=max_sum=0.
    for case in transfer['rows']:
        ids={ctx:tokenizer(case['prompts'][ctx],return_tensors='pt',add_special_tokens=False).input_ids for ctx in ('code','color')}
        diff=(ids['code'][0]!=ids['color'][0]).nonzero().flatten().tolist()
        if len(diff)!=1:raise RuntimeError('label token alignment changed')
        label=diff[0];target=case['target_id'];rival=case['code_top_id'];gap=case['donor_gap']
        if not case['eligible']:raise RuntimeError('prior eligible set changed')
        for ctx in ('code','color'):
            measurements={}
            for mask in range(8):
                group=[heads[i] for i in range(3) if mask&(1<<i)]
                with edge_intervention(modules,group,label) as log:
                    logits=model(input_ids=ids[ctx],use_cache=False,logits_to_keep=1).logits[0,-1].float()
                max_formula=max(max_formula,log['max_formula_error'])
                measurements[mask]={'margin':float(logits[target]-logits[rival]),'greedy_id':int(logits.argmax()),'edges':log['edges']}
            native=measurements[0]['margin'];values={mask:(native-v['margin'])/gap for mask,v in measurements.items()}
            contribution=shapley(values,3)
            max_sum=max(max_sum,abs(sum(contribution)-values[7]))
            old=prior_rows[case['case']]['arms'][ctx+'_selected_label']['margin']
            max_replay=max(max_replay,abs(measurements[7]['margin']-old),abs(native-prior_rows[case['case']][ctx+'_margin']))
            rows.append({'case':case['case'],'context':ctx,'gap':gap,
              'subset_measurements':[{'mask':m,**measurements[m],'normalized_removal':values[m]} for m in range(8)],
              'shapley_normalized_removal':contribution,
              'full_minus_single_sum':values[7]-sum(values[1<<i] for i in range(3))})
        print(f'Completed factorial case {case["case"]+1}/8',flush=True)
    if max(max_replay,max_formula)>1e-5 or max_sum>1e-12:raise RuntimeError('replay, edge formula or attribution check failed')
    return {'checkpoint':str(checkpoint),'torch':torch.__version__,'transformers':transformers.__version__,
      'model_dtype':str(next(model.parameters()).dtype),'device':'cpu','heads':heads,
      'max_prior_replay_error':max_replay,'max_edge_formula_error':max_formula,'max_shapley_sum_error':max_sum,
      'transfer_sha256':sha256(transfer_path.read_bytes()).hexdigest(),'selection_sha256':sha256(selection_path.read_bytes()).hexdigest(),
      'edge_sha256':sha256(edge_path.read_bytes()).hexdigest(),'source_sha256':sha256(Path(__file__).read_bytes()).hexdigest(),'rows':rows}

if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('checkpoint',type=Path);p.add_argument('transfer',type=Path);p.add_argument('selection',type=Path);p.add_argument('edge',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(run(a.checkpoint,a.transfer,a.selection,a.edge),indent=2,allow_nan=False)+'\n',encoding='utf8')
