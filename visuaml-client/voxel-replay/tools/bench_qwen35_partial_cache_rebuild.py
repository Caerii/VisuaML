"""Rebuild later Qwen3.5 cache layers from a retained boundary activation."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import statistics
import time

import torch
import transformers
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_causal_mask

from bench_qwen35_cache_migration_cost import TEXT

BOUNDARY, LENGTHS, REPEATS, LR = 20, (16, 64), 3, .0001


def run(checkpoint):
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(checkpoint, dtype=torch.float32,
                                                              local_files_only=True).eval()
    text = model.model.language_model
    parameter = text.layers[BOUNDARY].linear_attn.out_proj.weight
    source = parameter.detach().clone()
    all_ids = tok(TEXT, add_special_tokens=False).input_ids
    rows = []
    for length in LENGTHS:
        ids = torch.tensor([all_ids[:length]])
        next_token = torch.tensor([[all_ids[length]]])
        captured = []
        hook = text.layers[BOUNDARY].register_forward_pre_hook(lambda _m, args: captured.append(args[0].detach().clone()))
        with torch.no_grad():
            original = model(input_ids=ids, use_cache=True, logits_to_keep=1).past_key_values
        hook.remove()
        if len(captured) != 1:
            raise AssertionError('Expected one retained activation')
        activation = captured[0]
        for p in model.parameters():
            p.requires_grad_(False)
        parameter.requires_grad_(True)
        optimizer = torch.optim.Adam([parameter], lr=LR, foreach=False)
        loss = model(input_ids=ids, labels=ids, use_cache=False).loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        def full():
            return model(input_ids=ids, use_cache=True, logits_to_keep=1).past_key_values
        def partial():
            cache = DynamicCache(config=text.config)
            positions = torch.arange(length).view(1, 1, -1).expand(4, 1, -1)
            causal = create_causal_mask(config=text.config, inputs_embeds=activation, attention_mask=None,
                                        past_key_values=cache, position_ids=positions[0])
            embeddings = text.rotary_emb(activation, positions[1:])
            hidden = activation
            for i in range(BOUNDARY, len(text.layers)):
                mask = None if text.config.layer_types[i] == 'linear_attention' else causal
                hidden = text.layers[i](hidden, position_embeddings=embeddings, attention_mask=mask,
                                        position_ids=positions[0], past_key_values=cache, use_cache=True)
            for i in range(BOUNDARY):
                cache.layers[i] = deepcopy(original.layers[i])
            return cache
        def compare(a, b):
            values = {}
            for i, (x, y) in enumerate(zip(a.layers, b.layers)):
                for field in ('recurrent_states', 'conv_states', 'keys', 'values'):
                    v, w = getattr(x, field, None), getattr(y, field, None)
                    if v is None and w is None:
                        continue
                    if v is None or w is None or v.shape != w.shape:
                        raise ValueError(f'cache mismatch {i}:{field}')
                    values[f'{i}:{field}'] = float((v-w).abs().max())
            return values
        with torch.no_grad():
            partial(); full()
            times = {'partial': [], 'full': []}
            for j in range(REPEATS):
                for name in (('partial', 'full') if j % 2 == 0 else ('full', 'partial')):
                    start = time.perf_counter()
                    cache = partial() if name == 'partial' else full()
                    times[name].append(time.perf_counter() - start)
                    del cache
            partial_cache, full_cache = partial(), full()
            gaps = compare(partial_cache, full_cache)
            partial_logits = model(input_ids=next_token, past_key_values=partial_cache, use_cache=True).logits.float()
            full_logits = model(input_ids=next_token, past_key_values=full_cache, use_cache=True).logits.float()
            rows.append({'prefix_tokens': length, 'retained_activation_bytes': activation.numel() * activation.element_size(),
                         'seconds': times, 'median_seconds': {k: statistics.median(v) for k,v in times.items()},
                         'cache_component_max_abs': gaps, 'max_cache_abs_gap': max(gaps.values()),
                         'next_logit_max_abs_gap': float((partial_logits-full_logits).abs().max()),
                         'next_greedy_agrees': bool(partial_logits.argmax() == full_logits.argmax()),
                         'training_loss': float(loss.detach())})
            parameter.copy_(source)
        print(f'Partial cache rebuild measured: {length} tokens', flush=True)
    return {'checkpoint': str(checkpoint), 'device': 'cpu', 'dtype': 'float32', 'torch': torch.__version__,
            'transformers': transformers.__version__, 'boundary_layer': BOUNDARY, 'learning_rate': LR,
            'repeats': REPEATS, 'rows': rows, 'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2) + '\n', encoding='utf8')
