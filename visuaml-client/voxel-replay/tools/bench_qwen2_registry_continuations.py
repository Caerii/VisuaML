"""Score short greedy continuations for the registry parser comparison."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re
import torch
import transformers
from transformers import AutoTokenizer,Qwen2ForCausalLM

HORIZON=6

def first_word(text):
    match=re.search(r'[A-Za-z]+',text)
    return None if match is None else match.group(0).lower()

@torch.no_grad()
def run(checkpoint,prior_path):
    torch.set_num_threads(2);prior=json.loads(prior_path.read_text(encoding='utf8'))
    model=Qwen2ForCausalLM.from_pretrained(checkpoint,local_files_only=True,attn_implementation='eager',dtype=torch.float32).eval()
    tokenizer=AutoTokenizer.from_pretrained(checkpoint,local_files_only=True)
    rows=[]
    for item in prior['rows']:
        for arm in ('raw','appended','reconstructed'):
            prompt=item['contexts'][arm];ids=tokenizer(prompt,return_tensors='pt',add_special_tokens=False).input_ids
            if ids[0].tolist()!=item['arms'][arm]['input_ids']:raise RuntimeError('prompt token IDs changed')
            generated=[];state=model(input_ids=ids,use_cache=True);logits=state.logits[0,-1].float()
            for step in range(HORIZON):
                token=int(logits.argmax());generated.append(token)
                if step==0 and token!=item['arms'][arm]['greedy_token_id']:raise RuntimeError('first token did not reproduce')
                if token==tokenizer.eos_token_id:break
                state=model(input_ids=torch.tensor([[token]]),past_key_values=state.past_key_values,use_cache=True)
                logits=state.logits[0,-1].float()
            text=tokenizer.decode(generated);word=first_word(text)
            rows.append({'case':item['case'],'arm':arm,'expected_current':item['expected_current'],
              'generated_token_ids':generated,'generated_text':text,'first_word':word,
              'first_word_correct':word==item['expected_current'],'eos_reached':bool(generated[-1]==tokenizer.eos_token_id)})
        print(f'Completed record {item["case"]+1}/8',flush=True)
    return {'checkpoint':str(checkpoint),'torch':torch.__version__,'transformers':transformers.__version__,
       'device':'cpu','model_dtype':str(next(model.parameters()).dtype),'horizon':HORIZON,
       'prior_sha256':sha256(prior_path.read_bytes()).hexdigest(),
       'source_sha256':sha256(Path(__file__).read_bytes()).hexdigest(),'rows':rows}

if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('checkpoint',type=Path);p.add_argument('prior',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(run(a.checkpoint,a.prior),indent=2,allow_nan=False)+'\n',encoding='utf8')
