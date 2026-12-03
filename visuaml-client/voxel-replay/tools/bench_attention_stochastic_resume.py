"""Resume rewritten attention with dropout and a saved CPU random state."""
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
from bench_attention_adam_resume import inputs
from bench_real_attention_adam_transport import AdamInOriginalCoordinates
from bench_real_attention_anisotropic import transform
from bench_real_attention_gauge import HELDOUT, TRAIN, trainable

SEED = 731722


def stochastic_step(model, attention, optimizer, training, mapping):
    index = int(torch.randint(len(training), (1,)).item())
    model.train()
    loss = train_step(model, attention, optimizer, [training[index]], mapping)
    return index, loss


def trace(model, optimizer, mapping, training, heldout):
    attention = trainable(model)
    outputs, losses, choices = [], [], []
    for step in range(AFTER + 1):
        model.eval()
        with torch.no_grad():
            outputs.append(torch.cat([model(input_ids=x, use_cache=False).logits[:, -1].float() for x in heldout]))
        if step < AFTER:
            index, loss = stochastic_step(model, attention, optimizer, training, mapping)
            choices.append(index)
            losses.append(loss)
    return {'logits': outputs, 'losses': losses, 'choices': choices}


def worker(checkpoint, bundle, output):
    torch.set_num_threads(4)
    payload = torch.load(bundle, weights_only=True, map_location='cpu')
    if payload['format'] != 'visuaml-adam-stochastic-v1' or payload['step'] != WARMUP:
        raise ValueError('Unexpected checkpoint format or step')
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(checkpoint, local_files_only=True).eval()
    model.load_state_dict(payload['model'], strict=True)
    optimizer = AdamInOriginalCoordinates()
    optimizer.step_number, optimizer.moments = payload['step'], payload['moments']
    scales = torch.linspace(.5, 2., model.transformer.h[0].attn.c_proj.weight.shape[0])
    mapping = (scales, scales, scales.reciprocal()[:, None])
    training, heldout = inputs(tok, TRAIN), inputs(tok, HELDOUT)
    models = {'restored': model, 'transported': deepcopy(model), 'wrong_rng': deepcopy(model)}
    transform(models['transported'], scales)
    transform(models['wrong_rng'], scales)
    optimizers = {name: deepcopy(optimizer) for name in models}
    results = {}
    for name, instance in models.items():
        if name == 'wrong_rng':
            torch.manual_seed(SEED + 99)
        else:
            torch.set_rng_state(payload['rng'])
        results[name] = trace(instance, optimizers[name], mapping if name != 'restored' else (1., 1., 1.),
                              training, heldout)
    torch.save(results, output)


def run(checkpoint):
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(checkpoint, local_files_only=True).eval()
    attention, optimizer = trainable(model), AdamInOriginalCoordinates()
    training, heldout = inputs(tok, TRAIN), inputs(tok, HELDOUT)
    torch.manual_seed(SEED)
    warmup = [stochastic_step(model, attention, optimizer, training, (1., 1., 1.)) for _ in range(WARMUP)]
    with TemporaryDirectory(prefix='visuaml-stochastic-resume-') as temporary:
        bundle, output = Path(temporary) / 'checkpoint.pt', Path(temporary) / 'resumed.pt'
        torch.save({'format': 'visuaml-adam-stochastic-v1', 'model': model.state_dict(),
                    'step': optimizer.step_number, 'moments': optimizer.moments, 'rng': torch.get_rng_state()}, bundle)
        checkpoint_hash = sha256(bundle.read_bytes()).hexdigest()
        baseline = trace(model, optimizer, (1., 1., 1.), training, heldout)
        process = subprocess.run([sys.executable, __file__, '--worker', str(checkpoint), str(bundle), str(output)],
                                 capture_output=True, text=True, check=True)
        resumed = torch.load(output, weights_only=True, map_location='cpu')
    traces = [{'steps_after_resume': step,
               'max_heldout_logit_gaps': {name: float((baseline['logits'][step] - result['logits'][step]).abs().max())
                                          for name, result in resumed.items()}}
              for step in range(AFTER + 1)]
    return {'checkpoint': str(checkpoint), 'checkpoint_sha256': checkpoint_hash, 'device': 'cpu',
            'torch': torch.__version__, 'seed': SEED, 'dropout_enabled_during_training': True,
            'sampling': 'one of two fixed prompts sampled with replacement each step',
            'dropout_probabilities': {'attention': model.config.attn_pdrop, 'residual': model.config.resid_pdrop,
                                      'embedding': model.config.embd_pdrop},
            'warmup_choices_and_losses': warmup, 'baseline_choices': baseline['choices'],
            'resumed_choices': {name: result['choices'] for name, result in resumed.items()},
            'baseline_losses': baseline['losses'], 'resumed_losses': {name: result['losses'] for name, result in resumed.items()},
            'traces': traces, 'worker_exit_code': process.returncode,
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
