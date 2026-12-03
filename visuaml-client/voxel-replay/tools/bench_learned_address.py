"""Learn a nuisance subspace from paired views and test new identities."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

DIM = 32
RANK = 8
TRAIN_KEYS = 2048
TEST_KEYS = 256
SEEDS = (30313, 47417, 59693)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def sample_noise(rng, count, basis, magnitude):
    return magnitude * (unit(rng.normal(size=(count, basis.shape[1]))) @ basis.T)


def accuracy(database, queries, projection):
    keys = unit(database @ projection)
    query = unit(queries @ projection)
    return float(np.mean(np.argmax(query @ keys.T, axis=1) == np.arange(len(query))))


def evaluate(seed):
    rng = np.random.default_rng(seed)
    # The evaluation shift is orthogonal to the training nuisance subspace.
    frame, _ = np.linalg.qr(rng.normal(size=(DIM, DIM)))
    train_basis = frame[:, :RANK]
    shifted_basis = frame[:, RANK:2 * RANK]
    identities = unit(rng.normal(size=(TRAIN_KEYS, DIM)))
    left = identities + sample_noise(rng, TRAIN_KEYS, train_basis, 1.)
    right = identities + sample_noise(rng, TRAIN_KEYS, train_basis, 1.)
    difference = left - right
    _, _, vh = np.linalg.svd(difference, full_matrices=False)
    learned_basis = vh[:RANK].T
    learned = np.eye(DIM) - learned_basis @ learned_basis.T
    random_basis, _ = np.linalg.qr(rng.normal(size=(DIM, RANK)))
    random_projection = np.eye(DIM) - random_basis @ random_basis.T
    # Identities and noise in this partition were not used to estimate a basis.
    unseen = unit(rng.normal(size=(TEST_KEYS, DIM)))
    database = unseen + sample_noise(rng, TEST_KEYS, train_basis, 1.)
    views = {
        'ordinary': unseen + sample_noise(rng, TEST_KEYS, train_basis, 1.),
        'strong_known_nuisance': unseen + sample_noise(rng, TEST_KEYS, train_basis, 3.),
        'strong_new_nuisance': unseen + sample_noise(rng, TEST_KEYS, shifted_basis, 3.),
    }
    methods = {'raw': np.eye(DIM), 'learned': learned, 'random': random_projection}
    return {'seed': seed,
            'train_nuisance_capture': float(np.linalg.norm(learned_basis.T @ train_basis, 'fro') ** 2 / RANK),
            'results': {name: {method: accuracy(database, query, proj) for method, proj in methods.items()}
                        for name, query in views.items()},
            # This ceiling uses unavailable clean identity vectors on both sides.
            'clean_key_oracle': accuracy(unseen, unseen, np.eye(DIM))}


def run():
    return {'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
            'numpy': np.__version__, 'dimension': DIM, 'nuisance_rank': RANK,
            'training_pairs': TRAIN_KEYS, 'unseen_keys': TEST_KEYS,
            'seeds': SEEDS, 'per_seed': [evaluate(seed) for seed in SEEDS]}


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__); parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), indent=2, allow_nan=False) + '\n', encoding='utf8')
