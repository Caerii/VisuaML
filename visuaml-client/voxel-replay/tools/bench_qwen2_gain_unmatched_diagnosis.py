"""Replay matched-gain cases to diagnose their initial gradient paths."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import bench_qwen2_gradient_path_alignment as alignment
from bench_qwen2_attention_gain_match import PROMPTS

REPRO_TOL=1e-5


def run(checkpoint,prior_path):
    prior=json.loads(prior_path.read_text(encoding='utf8'))
    if tuple(prior['prompts'])!=PROMPTS:
        raise ValueError('prior prompts do not match the frozen fixture')
    alignment.PROMPTS=PROMPTS
    result=alignment.run(checkpoint)
    expected={(r['prompt_index'],r['layer'],r['head']):r for r in prior['rows']}
    max_error=0.
    for row in result['rows']:
        original=expected[(row['prompt_index'],row['layer'],row['head'])]
        if row['clean_top_ids']!=original['clean_top_ids']:
            raise RuntimeError('original top-two token IDs did not reproduce')
        if row['arm']=='last':
            previous=original['target_final_position']['margin_change']
        else:
            samples=[s for s in original['all_samples'] if abs(s['dose']-.1)<1e-12]
            if len(samples)!=1:raise RuntimeError('expected one original 10% all-position sample')
            previous=samples[0]['margin_change']
        error=abs(previous-row['dose_changes']['0.1'])
        row['prior_ten_percent_change']=previous
        row['prior_abs_error']=error
        row['original_matched']=original['matched']
        max_error=max(max_error,error)
    if max_error>REPRO_TOL:raise RuntimeError(f'prior effect mismatch: {max_error}')
    result.update({'prior_sha256':sha256(prior_path.read_bytes()).hexdigest(),
        'replay_source_sha256':sha256(Path(__file__).read_bytes()).hexdigest(),
        'maximum_prior_abs_error':max_error,'prior_reproduction_tolerance':REPRO_TOL,
        'analysis_is_posthoc':True})
    return result

if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('checkpoint',type=Path);p.add_argument('prior',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(run(a.checkpoint,a.prior),indent=2,allow_nan=False)+'\n',encoding='utf8')
