"""Test AdamW transport after warmup on trained expert and attention motifs."""
from hashlib import sha256
from io import BytesIO
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import torch

import evaluate_trained_motif_transfer as trained
from evaluate_optimizer_basis_transport import run_case


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--reload', action='store_true', help='compare against the saved receipt')
    args = parser.parse_args()
    torch.set_num_threads(1)
    raw = (trained.OUT / 'models.pt').read_bytes()
    data = torch.load(BytesIO(raw), weights_only=True)
    cases = []
    for (motif, seed), state in sorted(data['models'].items()):
        factors = (state['encoder'][0], state['readout'][0])
        width = len(factors[0])
        for circuit in ('expert', 'attention'):
            for kind in ('monomial', 'dense'):
                rng = np.random.default_rng(82713 + seed + motif * 2000)
                initial = factors
                if circuit == 'attention':
                    q, k = torch.from_numpy(rng.normal(size=(2, width, width))) / width**.5
                    initial = (q, k, *factors)
                cases.append({'motif': motif, 'seed': seed, 'circuit': circuit, 'basis': kind,
                              'arms': run_case(initial, rng, 'adamw', kind)})
    migrated = [c['arms']['migrated_diagonal']['maximum_heldout_gap'] for c in cases
                if 'migrated_diagonal' in c['arms']]
    summary = {'cases': len(cases),
               'source_max_gap': max(c['arms']['source_state']['maximum_heldout_gap'] for c in cases),
               'two_rewrites_max_gap': max(c['arms']['source_state_two_rewrites']['maximum_heldout_gap'] for c in cases),
               'monomial_cases': len(migrated), 'monomial_max_gap': max(migrated),
               'copied_state_median_gap': float(np.median([c['arms']['ordinary_copied_state']['maximum_heldout_gap'] for c in cases])),
               'reset_median_gap': float(np.median([c['arms']['ordinary_reset']['maximum_heldout_gap'] for c in cases]))}
    tool_dir = Path(__file__).parent
    sources = ('evaluate_adamw_basis_transport.py', 'evaluate_optimizer_basis_transport.py',
               'optimizer_basis_transport.py', 'evaluate_learning_motif_transport.py')
    result = {'format': 'visuaml-adamw-basis-transport-v1', 'archive_sha256': sha256(raw).hexdigest(),
              'source_sha256': {name: sha256((tool_dir / name).read_bytes()).hexdigest() for name in sources},
              'torch': torch.__version__, 'numpy': np.__version__,
              'weight_decay': .1, 'warmup_steps': 7, 'continued_steps': 16, 'summary': summary, 'cases': cases}
    path = trained.OUT.parent / 'adamw-basis-transport.json'
    if args.reload:
        assert result == json.loads(path.read_text(encoding='utf-8')), 'saved receipt differs'
    else:
        path.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
