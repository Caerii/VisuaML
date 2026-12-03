"""Compare frozen cross-task corrections with removing a known added prefix."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

import bench_reference_cross_task_dose as prior


@torch.inference_mode()
def run(checkpoint, receipt_path):
    frozen = json.loads(receipt_path.read_text(encoding='utf8'))
    if frozen['checkpoint'] != str(checkpoint) or frozen['source_sha256'] != sha256(Path(prior.__file__).read_bytes()).hexdigest():
        raise ValueError('Checkpoint or calibration source differs from receipt')
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(checkpoint, local_files_only=True).eval()
    baselines = {}
    for subject in prior.HELDOUT:
        prompt = f'Question: What is the chemical symbol for {subject}? Answer:'
        tokens = tok(prompt, return_tensors='pt', add_special_tokens=False)
        answer = tok.encode(prior.ANSWERS[subject], add_special_tokens=False)
        if len(answer) != 1 or tok.encode(prompt + prior.ANSWERS[subject], add_special_tokens=False) != tokens.input_ids[0].tolist() + answer:
            raise ValueError(f'answer boundary mismatch: {subject}')
        out = model(**tokens, use_cache=False)
        lp = F.log_softmax(out.logits[0, -1].float(), dim=-1)
        baselines[subject] = {'answer_nll': float(-lp[answer[0]]),
                              'correct_greedy': bool(lp.argmax() == answer[0]),
                              'greedy_token': int(lp.argmax()),
                              'greedy_text': tok.decode([int(lp.argmax())])}
    rows = []
    for case in frozen['results']:
        for subject, scores in case['heldout'].items():
            arms = {'simpler_prompt': baselines[subject], 'original_prefix': scores['0.0'],
                    'calibrated_kl': scores[str(case['selected']['kl'])],
                    'calibrated_answer': scores[str(case['selected']['answer_nll'])]}
            rows.append({'prefix': case['prefix'], 'subject': subject, 'arms': arms})
    return {'checkpoint': str(checkpoint), 'device': 'cpu', 'torch': torch.__version__,
            'calibration_receipt_sha256': sha256(receipt_path.read_bytes()).hexdigest(),
            'simpler_prompt_unique_prefills': len(prior.HELDOUT),
            'calibration_reference_and_target_unique_prefills': 12,
            'calibration_prefill_count_excludes_heldout': True,
            'rows': rows, 'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('receipt', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint, args.receipt), indent=2) + '\n', encoding='utf8')
