"""Test transfer of position and feature bases for Qwen 2B cache writes."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import torch
import transformers

import bench_qwen2b_rank_writes as rank_writes
from bench_qwen_recall_fresh import matched_queries
from qwen_attention_code_edit import prepare
from trace_qwen_memory_edit import Experiment


TEST_CASES = (
    ("Argentina", "blue chair", "gold chain"),
    ("Colombia", "gray coat", "green bowl"),
    ("Croatia", "red dress", "black sock"),
    ("Ecuador", "white dog", "brown bag"),
    ("Hungary", "pink skirt", "black ship"),
    ("Serbia", "gold star", "red hat"),
    ("Tunisia", "green glass", "blue pen"),
    ("Ukraine", "dark door", "white flag"),
)
DISTRACTOR = "\nThe baker swept the floor. The bus waited across the street."
RANDOM_SEED = 184017


def fit_bases(matrices):
    """Fit orthonormal bases for the respective position and feature cuts."""
    position_stack = torch.cat(matrices, dim=1)
    feature_stack = torch.cat(matrices, dim=0)
    position_basis, position_singular, _ = torch.linalg.svd(position_stack, full_matrices=False)
    _, feature_singular, feature_right = torch.linalg.svd(feature_stack, full_matrices=False)
    return position_basis[:, :4], feature_right[:4].T, position_singular, feature_singular


def collect_training_matrices(exp, layers, *, prepare_case=prepare):
    matrices = []
    for entity, old, new in rank_writes.CASES:
        case = prepare_case(exp, entity, old, new, rank_writes.DISTRACTOR)
        if case is None:
            raise RuntimeError(f"Training cache alignment changed for {entity}")
        _, prefixes, _, _, _, spans = case
        window = slice(spans["code"].start, spans["distractor"].start)
        base, donor = (exp.prefill(prefix) for prefix in prefixes)
        original = rank_writes.cache_matrix(base, layers, window).cpu().double()
        desired = rank_writes.cache_matrix(donor, layers, window).cpu().double()
        matrices.append((desired - original).flatten(1))
    return matrices


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    raw = args.training_receipt.read_bytes()
    prior = json.loads(raw)
    tokenizer = sha256((args.checkpoint / "tokenizer.json").read_bytes()).hexdigest()
    if (args.checkpoint.name, tokenizer) != (prior["checkpoint"], prior["tokenizer_sha256"]):
        raise ValueError("Model differs from the training receipt.")
    expected_cases = [tuple(row[k] for k in ("entity", "old", "new")) for row in prior["results"]]
    if (expected_cases != list(rank_writes.CASES) or prior["distractor"] != rank_writes.DISTRACTOR
            or any(row.get("excluded") for row in prior["results"])):
        raise ValueError("Training examples differ from the frozen rank study.")
    exp = Experiment(args.checkpoint, args.device)
    layers = [i for i, kind in enumerate(exp.model.config.text_config.layer_types) if kind == "full_attention"]
    wordings = matched_queries(exp)
    started = perf_counter()
    matrices = collect_training_matrices(exp, layers)
    position, feature, pos_s, feat_s = fit_bases(matrices)
    fit_seconds = perf_counter() - started
    rng = torch.Generator().manual_seed(RANDOM_SEED)
    random = torch.linalg.qr(torch.randn(position.shape[0], 2, generator=rng, dtype=position.dtype)).Q

    def build_writes(delta, code_count):
        if delta.shape != matrices[0].shape or code_count != 2:
            raise ValueError("Test cache has a different window geometry.")

        def position_write(basis):
            return basis @ (basis.T @ delta)

        def feature_write(basis):
            return (delta @ basis) @ basis.T

        return {"old": torch.zeros_like(delta), "full": delta,
                "per_fact_rank_two": rank_writes.truncated(delta, 2),
                "shared_position_two": position_write(position[:, :2]),
                "shared_position_four": position_write(position),
                "shared_feature_two": feature_write(feature[:, :2]),
                "shared_feature_four": feature_write(feature),
                "random_position_two": position_write(random)}

    results = rank_writes.measure_cases(exp, layers, wordings, TEST_CASES, DISTRACTOR, build_writes)
    return {"checkpoint": args.checkpoint.name, "tokenizer_sha256": tokenizer,
            "training_receipt_sha256": sha256(raw).hexdigest(),
            "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "measurement_source_sha256": sha256(Path(rank_writes.__file__).read_bytes()).hexdigest(),
            "device": args.device, "torch": torch.__version__, "transformers": transformers.__version__,
            "training_cases": rank_writes.CASES, "test_distractor": DISTRACTOR,
            "fit_seconds_including_prefill": fit_seconds, "random_seed": RANDOM_SEED,
            "position_singular_values": pos_s.tolist(), "feature_singular_values": feat_s.tolist(),
            "results": results}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("checkpoint", "training_receipt", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8")
