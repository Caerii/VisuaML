"""Audit whether a prior TV cap permits its requested target-token corrections."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import torch
import transformers
from transformers import AutoTokenizer,Qwen2ForCausalLM
from visuaml.fast_weights.distribution_bounds import winner_tv_bracket


def run(checkpoint,prior_path):
    torch.set_num_threads(2)
    prior=json.loads(prior_path.read_text(encoding='utf8'))
    model=Qwen2ForCausalLM.from_pretrained(checkpoint,local_files_only=True,attn_implementation='eager',dtype=torch.float32).eval()
    tokenizer=AutoTokenizer.from_pretrained(checkpoint,local_files_only=True)
    for p in model.parameters():p.requires_grad_(False)
    rows=[];max_replay_error=max_candidate_violation=0.
    for case in prior['cases']:
        ids=tokenizer(case['prompt'],return_tensors='pt',add_special_tokens=False).input_ids
        with torch.no_grad():logits=model(input_ids=ids,use_cache=False).logits[0,-1].float()
        target=case['target_id'];rival=int(logits.argmax())
        if rival!=case['clean_top_id']:raise RuntimeError('clean winner did not reproduce')
        error=abs(float(logits[target]-logits[rival])-case['clean_target_margin'])
        max_replay_error=max(max_replay_error,error)
        probability=logits.double().softmax(-1);lower,upper=winner_tv_bracket(probability,target)
        related=[v for r in prior['rows'] if r['case']==case['case'] for v in r['samples'] if v['target_correct']]
        violation=max((max(0.,float(lower)-v['target_tv']) for v in related),default=0.)
        max_candidate_violation=max(max_candidate_violation,violation)
        rows.append({'case':case['case'],'target_id':target,'rival_id':rival,
          'target_probability':float(probability[target]),'rival_probability':float(probability[rival]),
          'pairwise_lower_bound':float((probability[rival]-probability[target])/2),
          'winner_tv_lower':float(lower),'winner_tv_upper':float(upper),
          'cap':prior['target_tv_limit'],'cap_below_lower_bound':bool(prior['target_tv_limit']<float(lower)-1e-8),
          'prior_target_correct_candidates':len(related),'prior_correct_candidates_below_bound':sum(v['target_tv']<float(lower)-1e-6 for v in related),
          'margin_reproduction_abs_error':error})
        print(f'Checked case {case["case"]}',flush=True)
    if max_replay_error>1e-5 or max_candidate_violation>1e-6:raise RuntimeError('prior replay or candidate bound check failed')
    return {'checkpoint':str(checkpoint),'torch':torch.__version__,'transformers':transformers.__version__,
      'model_dtype':str(next(model.parameters()).dtype),'device':'cpu',
      'prior_sha256':sha256(prior_path.read_bytes()).hexdigest(),
      'source_sha256':sha256(Path(__file__).read_bytes()).hexdigest(),
      'primitive_sha256':sha256(Path(__file__).parents[2].joinpath('backend/visuaml/fast_weights/distribution_bounds.py').read_bytes()).hexdigest(),
      'max_margin_replay_error':max_replay_error,'max_candidate_bound_violation':max_candidate_violation,'rows':rows}

if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('checkpoint',type=Path);p.add_argument('prior',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(run(a.checkpoint,a.prior),indent=2,allow_nan=False)+'\n',encoding='utf8')
