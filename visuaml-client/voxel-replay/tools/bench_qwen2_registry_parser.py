"""Separate parsing and answer expression on fresh versioned-code prompts."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
import torch
import transformers
from transformers import AutoTokenizer,Qwen2ForCausalLM
from visuaml.fast_weights.registry_text import resolve_registry_update
from bench_qwen2_context_guarded_edits import BASE,guard_positions

CASES=(('red','amber'),('orange','blue'),('white','silver'),('yellow','purple'),
       ('gold','violet'),('lemon','green'),('coral','maple'),('purple','gold'))


def run(checkpoint):
    torch.set_num_threads(2)
    model=Qwen2ForCausalLM.from_pretrained(checkpoint,local_files_only=True,attn_implementation='eager',dtype=torch.float32).eval()
    tok=AutoTokenizer.from_pretrained(checkpoint,local_files_only=True)
    for p in model.parameters():p.requires_grad_(False)
    rows=[]
    for ci,(old,expected) in enumerate(CASES):
        record=f'The registry listed {old} before it was revised to {expected}. A historical note repeats {old}. The latest registry code is'
        t=perf_counter();resolved=resolve_registry_update(record);parse_seconds=perf_counter()-t
        target_ids=tok(' '+expected,add_special_tokens=False).input_ids
        if len(target_ids)!=1:raise ValueError('target is not a single token')
        target=target_ids[0]
        raw=BASE+record
        appended=BASE+record.removesuffix('The latest registry code is')+f'Verified registry record: the current code is {resolved.current}. The latest registry code is'
        reconstructed=BASE+f'The authoritative current registry code is {resolved.current}. The current registry code is'
        contexts={'raw':raw,'appended':appended,'reconstructed':reconstructed}
        results={}
        for arm,prompt in contexts.items():
            ids=tok(prompt,return_tensors='pt',add_special_tokens=False).input_ids
            flat=ids[0].tolist();guards=guard_positions(tok,prompt,flat)
            if tok(prompt+' '+expected,add_special_tokens=False).input_ids != flat+target_ids:
                raise ValueError('target boundary is misaligned')
            start=perf_counter()
            with torch.no_grad():logits=model(input_ids=ids,use_cache=False).logits[0].float()
            elapsed=perf_counter()-start
            results[arm]={'input_ids':flat,'target_correct':bool(logits[-1].argmax()==target),
              'greedy_token_id':int(logits[-1].argmax()),
              'greedy_token_text':tok.decode([int(logits[-1].argmax())]),
              'target_probability':float(logits[-1].double().softmax(-1)[target]),
              'guards_correct':[bool(logits[pos].argmax()==a) for pos,a in guards],
              'model_seconds':elapsed}
        rows.append({'case':ci,'record':record,'expected_current':expected,'parsed_previous':resolved.previous,
          'parsed_current':resolved.current,'parse_correct':resolved.previous==old and resolved.current==expected,
          'parse_seconds':parse_seconds,'contexts':contexts,'arms':results})
        print(f'Completed record {ci+1}/{len(CASES)}',flush=True)
    return {'checkpoint':str(checkpoint),'torch':torch.__version__,'transformers':transformers.__version__,
      'device':'cpu','model_dtype':str(next(model.parameters()).dtype),'rows':rows,
      'source_sha256':sha256(Path(__file__).read_bytes()).hexdigest(),
      'parser_sha256':sha256(Path(__file__).parents[2].joinpath('backend/visuaml/fast_weights/registry_text.py').read_bytes()).hexdigest()}

if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('checkpoint',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(run(a.checkpoint),indent=2,allow_nan=False)+'\n',encoding='utf8')
