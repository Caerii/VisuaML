"""Test protected, answer-margin writes on fresh versioned-memory streams."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import bench_hybrid_long_version_stream as stream
import bench_protected_hybrid_stream as protected
from bench_hybrid_refinement_gate import logits
from train_hybrid_editable_memory import DOSES, SEEDS, HybridMemory, episode

SEED_OFFSET = 9473011  # independent of the preceding protected-stream study
MARGIN = 0.01
MAX_SWEEPS = 300


def project_halfspaces(a, b, max_sweeps=MAX_SWEEPS, tol=1e-7):
    """Approximate the smallest vector satisfying a @ x >= b, with KKT checks.

    Dual coordinate ascent preserves x = a.T @ dual. Failure to converge is
    reported, never treated as a certificate of infeasibility.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    norms = np.einsum('ij,ij->i', a, a)
    if np.any((norms < 1e-20) & (b > tol)):
        return None, 'zero_influence', 0
    x = np.zeros(a.shape[1]); dual = np.zeros(len(b))
    for sweep in range(max_sweeps):
        for i in range(len(b)):
            if norms[i] < 1e-20:
                continue
            next_dual = max(0., dual[i] + (b[i] - a[i] @ x) / norms[i])
            x += (next_dual - dual[i]) * a[i]
            dual[i] = next_dual
        slack = a @ x - b
        if np.min(slack) >= -tol and np.max(np.abs(dual * slack)) <= tol:
            return x, 'converged', sweep + 1
    return None, 'not_converged', max_sweeps


@torch.no_grad()
def margin_patch(model, source, offset, slot, wanted, calibration, counts, *, verification=None):
    started = perf_counter()
    address = source.address[0]
    q = address[slot].double().numpy()
    guards = address[torch.arange(len(address)) != slot].double().numpy()
    # An SVD projection remains well-defined even if the guard rows are dependent.
    _, s, vh = np.linalg.svd(guards, full_matrices=False)
    rank = int(np.sum(s > (s[0] * max(guards.shape) * np.finfo(float).eps))) if len(s) else 0
    u = q - (q @ vh[:rank].T) @ vh[:rank]
    length = np.linalg.norm(u)
    if length < 1e-10:
        counts['no_protected_direction'] += 1
        counts['solver_seconds'] += perf_counter() - started
        return None
    u /= length
    charts = torch.cat((source.address, calibration))
    verification_charts = charts if verification is None else torch.cat((charts, verification))
    scores = logits(model, source, charts, offset[0])[:, slot].double().numpy()
    queries = charts[:, slot].double().numpy()
    scale = float((model.delta.output_scale.exp() * (1 - model.attention_weight.sigmoid())).item())
    influence = scale * (queries @ u)
    target = int(wanted[slot]); classes = scores.shape[-1]
    normals, lower = [], []
    for chart in range(len(charts)):
        for rival in range(classes):
            if rival == target:
                continue
            row = np.zeros(classes); row[target] = influence[chart]; row[rival] = -influence[chart]
            normals.append(row)
            lower.append(MARGIN - (scores[chart, target] - scores[chart, rival]))
    vector, status, sweeps = project_halfspaces(normals, lower)
    counts['solver_' + status] += 1
    counts['solver_sweeps'] += sweeps
    counts['solver_seconds'] += perf_counter() - started
    if vector is None:
        return None
    matrix = np.outer(u, vector)
    norm = float(np.linalg.norm(matrix))
    for dose in DOSES:
        delta = torch.from_numpy(matrix * (min(1., dose / norm) if norm else 1.)).to(offset.dtype).unsqueeze(0)
        if float(delta.norm()) > dose + 1e-5:
            raise RuntimeError('margin edit exceeded cap')
        error = float((address[torch.arange(len(address)) != slot] @ delta[0]).abs().max())
        counts['max_guard_error'] = max(counts['max_guard_error'], error)
        if error > 1e-5:
            raise RuntimeError('protected source reads changed')
        candidate = offset + delta
        native = logits(model, source, verification_charts, candidate[0]).argmax(-1)
        counts['candidate_doses'] += 1
        counts['verification_reads'] += len(verification_charts) * protected.RECORDS
        if bool(native.eq(wanted).all()):
            return candidate
    return None


@torch.no_grad()
def run(checkpoint):
    torch.set_num_threads(1)
    weights = torch.load(checkpoint, map_location='cpu', weights_only=True)
    old_patch, old_writes, old_touched = stream.patch, stream.WRITES, stream.TOUCHED
    stream.WRITES, stream.TOUCHED = protected.WRITES, protected.TOUCHED
    names = ('rank_one', 'protected', 'margin', 'rebuild', 'retrieval')
    aggregate = {name: Counter() for name in names}; per_seed = []
    try:
        for seed in SEEDS:
            model = HybridMemory().eval(); model.load_state_dict(weights[f'{seed}:cross_context'])
            rng = torch.Generator().manual_seed(seed + SEED_OFFSET)
            summaries = {name: Counter() for name in names}
            for trial in range(protected.STREAMS):
                item = episode(rng, protected.RECORDS, .65, batch=1)
                initial, events, store = stream.fixture(item, rng)
                for name in names[trial % len(names):] + names[:trial % len(names)]:
                    stream.patch = {'protected': protected.protected_patch, 'margin': margin_patch}.get(name, old_patch)
                    policy = 'repair_rebuild' if name in ('rank_one', 'protected', 'margin') else name
                    row = stream.read_stream(model, item, initial, events, store, policy)
                    for field in ('max_offset_norm', 'max_guard_error'):
                        summaries[name][field] = max(summaries[name][field], row.pop(field, 0.))
                    summaries[name].update(row)
            for name, counts in summaries.items():
                per_seed.append({'seed': seed, 'policy': name, **dict(counts)})
                for key, value in counts.items():
                    if key in ('max_offset_norm', 'max_guard_error'):
                        aggregate[name][key] = max(aggregate[name][key], value)
                    else:
                        aggregate[name][key] += value
            print(f'Completed checkpoint {seed}', flush=True)
    finally:
        stream.patch, stream.WRITES, stream.TOUCHED = old_patch, old_writes, old_touched
    return {'checkpoint_sha256': sha256(checkpoint.read_bytes()).hexdigest(),
            'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
            'stream_sha256': sha256(Path(stream.__file__).read_bytes()).hexdigest(),
            'protected_sha256': sha256(Path(protected.__file__).read_bytes()).hexdigest(),
            'torch': torch.__version__, 'numpy': np.__version__, 'device': 'cpu',
            'seed_offset': SEED_OFFSET, 'streams_per_seed': protected.STREAMS, 'seeds': SEEDS,
            'writes': protected.WRITES, 'records': protected.RECORDS, 'doses': DOSES,
            'margin': MARGIN, 'max_sweeps': MAX_SWEEPS,
            'aggregate': {k: dict(v) for k, v in aggregate.items()}, 'per_seed': per_seed}


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path); parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2, allow_nan=False) + '\n', encoding='utf8')
