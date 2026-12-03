"""Compare uninterrupted training with a separately loaded rewritten checkpoint."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from bench_attention_adam_migration import AFTER, WARMUP, train_step
from bench_real_attention_adam_transport import AdamInOriginalCoordinates
from bench_real_attention_anisotropic import transform
from bench_real_attention_gauge import HELDOUT, TRAIN, trainable


def inputs(tokenizer, texts):
    return [tokenizer(text, return_tensors='pt', add_special_tokens=False).input_ids for text in texts]


def trace(model, optimizer, mapping, training, heldout):
    attention = trainable(model)
    snapshots = []
    losses = []
    for step in range(AFTER + 1):
        with torch.no_grad():
            snapshots.append(torch.cat([model(input_ids=x, use_cache=False).logits[:, -1].float() for x in heldout]))
        if step < AFTER:
            losses.append(train_step(model, attention, optimizer, training, mapping))
    return {'logits': snapshots, 'losses': losses}


def worker(checkpoint, bundle_path, output_path):
    torch.set_num_threads(4)
    payload = torch.load(bundle_path, weights_only=True, map_location='cpu')
    if payload['format'] != 'visuaml-adam-resume-v1' or payload['step'] != WARMUP:
        raise ValueError('Unexpected optimizer checkpoint format or step')
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(checkpoint, local_files_only=True).eval()
    model.load_state_dict(payload['model'], strict=True)
    optimizer = AdamInOriginalCoordinates()
    optimizer.step_number = payload['step']
    optimizer.moments = payload['moments']
    scales = torch.linspace(.5, 2., model.transformer.h[0].attn.c_proj.weight.shape[0])
    mappings = (scales, scales, scales.reciprocal()[:, None])
    training, heldout = inputs(tok, TRAIN), inputs(tok, HELDOUT)
    models = {'restored': model, 'transported': deepcopy(model), 'reset': deepcopy(model)}
    transform(models['transported'], scales)
    transform(models['reset'], scales)
    optimizers = {'restored': deepcopy(optimizer), 'transported': deepcopy(optimizer),
                  'reset': AdamInOriginalCoordinates()}
    results = {name: trace(model, optimizers[name], mappings if name == 'transported' else (1., 1., 1.),
                           training, heldout) for name, model in models.items()}
    torch.save(results, output_path)


def run(checkpoint):
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(checkpoint, local_files_only=True).eval()
    attention, optimizer = trainable(model), AdamInOriginalCoordinates()
    training, heldout = inputs(tok, TRAIN), inputs(tok, HELDOUT)
    warmup = [train_step(model, attention, optimizer, training, (1., 1., 1.)) for _ in range(WARMUP)]
    with TemporaryDirectory(prefix='visuaml-adam-resume-') as temporary:
        bundle, output = Path(temporary) / 'checkpoint.pt', Path(temporary) / 'resumed.pt'
        torch.save({'format': 'visuaml-adam-resume-v1', 'model': model.state_dict(),
                    'step': optimizer.step_number, 'moments': optimizer.moments}, bundle)
        bundle_hash = sha256(bundle.read_bytes()).hexdigest()
        baseline = trace(model, optimizer, (1., 1., 1.), training, heldout)
        process = subprocess.run([sys.executable, __file__, '--worker', str(checkpoint), str(bundle), str(output)],
                                 capture_output=True, text=True, check=True)
        resumed = torch.load(output, weights_only=True, map_location='cpu')
    traces = []
    for step in range(AFTER + 1):
        gaps = {name: float((baseline['logits'][step] - result['logits'][step]).abs().max())
                for name, result in resumed.items()}
        traces.append({'steps_after_resume': step, 'max_heldout_logit_gaps': gaps})
    return {'checkpoint': str(checkpoint), 'device': 'cpu', 'torch': torch.__version__,
            'checkpoint_sha256': bundle_hash, 'checkpoint_optimizer_step': WARMUP,
            'resumed_in_separate_process': True, 'warmup_loss': warmup,
            'uninterrupted_losses': baseline['losses'],
            'resumed_losses': {name: result['losses'] for name, result in resumed.items()},
            'steps_after_resume': AFTER, 'train': TRAIN, 'heldout': HELDOUT, 'traces': traces,
            'worker_exit_code': process.returncode,
            'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--worker', action='store_true')
    p.add_argument('checkpoint', type=Path)
    p.add_argument('input_or_output', type=Path)
    p.add_argument('worker_output', nargs='?', type=Path)
    args = p.parse_args()
    if args.worker:
        worker(args.checkpoint, args.input_or_output, args.worker_output)
    else:
        args.input_or_output.write_text(json.dumps(run(args.checkpoint), indent=2) + '\n', encoding='utf8')
