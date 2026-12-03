"""Measure how the final task label affects registry answer continuations."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re
import torch
import transformers
from transformers import AutoTokenizer,Qwen2ForCausalLM
from bench_qwen2_context_guarded_edits import BASE

FRESH=(('white','blue'),('red','violet'),('orange','green'),('lemon','purple'),
       ('coral','silver'),('gold','amber'),('blue','yellow'),('maple','red'))
LABELS=('code','color','word');HORIZON=6


def first_content(text):
    match=re.search(r'[A-Za-z]+|[0-9]+',text)
    return None if match is None else match.group(0).lower()

@torch.no_grad()
def run(checkpoint,prior_path):
    torch.set_num_threads(2);prior=json.loads(prior_path.read_text(encoding='utf8'))
    model=Qwen2ForCausalLM.from_pretrained(checkpoint,local_files_only=True,attn_implementation='eager',dtype=torch.float32).eval()
    tokenizer=AutoTokenizer.from_pretrained(checkpoint,local_files_only=True)
    cases=[(r['parsed_previous'],r['expected_current']) for r in prior['rows']]+list(FRESH)
    rows=[]
    for ci,(old,current) in enumerate(cases):
        for label in LABELS:
            prompt=BASE+f'The registry listed {old} before it was revised to {current}. A historical note repeats {old}. The latest registry {label} is'
            ids=tokenizer(prompt,return_tensors='pt',add_special_tokens=False).input_ids
            if ci<8 and label=='code' and ids[0].tolist()!=prior['rows'][ci]['arms']['raw']['input_ids']:
                raise RuntimeError('development code prompt did not reproduce')
            state=model(input_ids=ids,use_cache=True);logits=state.logits[0,-1].float();tokens=[]
            for step in range(HORIZON):
                token=int(logits.argmax());tokens.append(token)
                if ci<8 and label=='code' and step==0 and token!=prior['rows'][ci]['arms']['raw']['greedy_token_id']:
                    raise RuntimeError('development code first token did not reproduce')
                if token==tokenizer.eos_token_id:break
                state=model(input_ids=torch.tensor([[token]]),past_key_values=state.past_key_values,use_cache=True)
                logits=state.logits[0,-1].float()
            text=tokenizer.decode(tokens);content=first_content(text)
            rows.append({'case':ci,'split':'development' if ci<8 else 'fresh', 'old':old,'current':current,
              'label':label,'prompt':prompt,'input_ids':ids[0].tolist(),'generated_ids':tokens,
              'generated_text':text,'first_content':content,'correct':content==current,
              'first_content_is_digits':bool(content and content.isdigit())})
        print(f'Completed case {ci+1}/{len(cases)}',flush=True)
    return {'checkpoint':str(checkpoint),'torch':torch.__version__,'transformers':transformers.__version__,
      'model_dtype':str(next(model.parameters()).dtype),'device':'cpu','labels':LABELS,'horizon':HORIZON,
      'prior_sha256':sha256(prior_path.read_bytes()).hexdigest(),
      'source_sha256':sha256(Path(__file__).read_bytes()).hexdigest(),'rows':rows}

if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('checkpoint',type=Path);p.add_argument('prior',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(run(a.checkpoint,a.prior),indent=2,allow_nan=False)+'\n',encoding='utf8')
