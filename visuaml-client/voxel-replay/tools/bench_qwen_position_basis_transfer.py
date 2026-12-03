"""Transfer a cache write position basis across Qwen checkpoints."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import torch
import transformers

import bench_qwen2b_rank_writes as rank_writes
from bench_qwen2b_shared_write_basis import DISTRACTOR, RANDOM_SEED, TEST_CASES, collect_training_matrices
from bench_qwen_recall_fresh import matched_queries
from trace_qwen_memory_edit import Experiment


def position_basis(exp):
    layers = [i for i, kind in enumerate(exp.model.config.text_config.layer_types) if kind == "full_attention"]
    matrices = collect_training_matrices(exp, layers)
    left, singular, _ = torch.linalg.svd(torch.cat(matrices, dim=1), full_matrices=False)
    return left[:, :4], singular, layers


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    raw = args.source_receipt.read_bytes()
    prior = json.loads(raw)
    source_tokenizer = sha256((args.source / "tokenizer.json").read_bytes()).hexdigest()
    target_tokenizer = sha256((args.target / "tokenizer.json").read_bytes()).hexdigest()
    if (args.source.name, source_tokenizer) != (prior["checkpoint"], prior["tokenizer_sha256"]):
        raise ValueError("Source checkpoint differs from the shared-basis experiment.")
    if source_tokenizer != target_tokenizer or args.source.resolve() == args.target.resolve():
        raise ValueError("Expected distinct checkpoints with the same tokenizer.")
    if prior["training_cases"] != [list(case) for case in rank_writes.CASES]:
        raise ValueError("Training facts differ from the source experiment.")

    source_exp = Experiment(args.source, args.device)
    started = perf_counter()
    source, source_singular, source_layers = position_basis(source_exp)
    source_fit_seconds = perf_counter() - started
    torch.testing.assert_close(source_singular, torch.tensor(prior["position_singular_values"], dtype=source.dtype),
                               rtol=1e-8, atol=1e-8)
    del source_exp
    if torch.device(args.device).type == "cuda":
        torch.cuda.empty_cache()

    target_exp = Experiment(args.target, args.device)
    started = perf_counter()
    native, native_singular, target_layers = position_basis(target_exp)
    native_fit_seconds = perf_counter() - started
    if source.shape != native.shape:
        raise ValueError("Position coordinates have different dimensions.")
    generator = torch.Generator().manual_seed(RANDOM_SEED)
    random = torch.linalg.qr(torch.randn(native.shape, generator=generator, dtype=native.dtype)).Q

    def writes(delta, code_count):
        if delta.shape[0] != native.shape[0] or code_count != 2:
            raise ValueError("Test cache has a different position layout.")

        def project(basis):
            return basis @ (basis.T @ delta)

        return {"old": torch.zeros_like(delta), "full": delta,
                "per_fact_four": rank_writes.truncated(delta, 4),
                "source_two": project(source[:, :2]), "native_two": project(native[:, :2]),
                "source_four": project(source), "native_four": project(native),
                "random_four": project(random)}

    results = rank_writes.measure_cases(target_exp, target_layers, matched_queries(target_exp),
                                       TEST_CASES, DISTRACTOR, writes)
    overlap = {str(rank): torch.linalg.svdvals(source[:, :rank].T @ native[:, :rank]).tolist()
               for rank in (2, 4)}
    return {"source_checkpoint": args.source.name, "target_checkpoint": args.target.name,
            "tokenizer_sha256": target_tokenizer, "source_receipt_sha256": sha256(raw).hexdigest(),
            "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "device": args.device, "torch": torch.__version__, "transformers": transformers.__version__,
            "source_layers": source_layers, "target_layers": target_layers,
            "source_fit_seconds": source_fit_seconds, "native_fit_seconds": native_fit_seconds,
            "source_singular_values": source_singular.tolist(), "native_singular_values": native_singular.tolist(),
            "principal_angle_cosines": overlap, "random_seed": RANDOM_SEED,
            "test_distractor": DISTRACTOR, "results": results}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("source", "target", "source_receipt", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8")
