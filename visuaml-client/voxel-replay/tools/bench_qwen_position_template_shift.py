"""Transfer cache position directions through an inserted sentence."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import torch
import transformers

import bench_qwen2b_rank_writes as rank_writes
from bench_qwen2b_shared_write_basis import DISTRACTOR, RANDOM_SEED, TEST_CASES, collect_training_matrices
from bench_qwen_recall_fresh import matched_queries
from qwen_attention_code_edit import prepare
from trace_qwen_memory_edit import Experiment


INSERTION = "The clerk paused.\n"
ANCHOR = "\nThe country is "
INSERT_BEFORE_ROW = 3


def shifted_prepare(exp, entity, old, new, distractor):
    canonical = prepare(exp, entity, old, new, distractor)
    if canonical is None:
        return None
    texts, prefixes, answers, country, queries, spans = canonical
    if any(text.count(ANCHOR) != 1 for text in texts):
        return None
    shifted_texts = tuple(text.replace(ANCHOR, "\n" + INSERTION + ANCHOR[1:], 1) for text in texts)
    shifted_prefixes = tuple(exp.ids(text) for text in shifted_texts)
    insertion_index = spans["code"].start + INSERT_BEFORE_ROW
    increment = len(shifted_prefixes[0]) - len(prefixes[0])
    if increment <= 0 or any(
        len(shifted) != len(original) + increment
        or shifted[:insertion_index] != original[:insertion_index]
        or shifted[insertion_index + increment:] != original[insertion_index:]
        for original, shifted in zip(prefixes, shifted_prefixes, strict=True)
    ):
        return None
    for text, tokens in zip(shifted_texts, shifted_prefixes, strict=True):
        if len(exp.ids(text.removesuffix(distractor))) != spans["distractor"].start + increment:
            return None
        for suffix in ("\nArchive code:", "\nThe country is"):
            if exp.ids(text + suffix) != tokens + exp.ids(suffix):
                return None
    shifted_spans = dict(spans)
    for name in ("distractor", "distractor_first", "distractor_second"):
        span = spans[name]
        shifted_spans[name] = slice(span.start + increment, span.stop + increment)
    return shifted_texts, shifted_prefixes, answers, country, queries, shifted_spans


def fit_position(matrices):
    left, singular, _ = torch.linalg.svd(torch.cat(matrices, dim=1), full_matrices=False)
    return left[:, :4], singular


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    raw = args.source_receipt.read_bytes()
    prior = json.loads(raw)
    tokenizer = sha256((args.checkpoint / "tokenizer.json").read_bytes()).hexdigest()
    if (args.checkpoint.name, tokenizer) != (prior["checkpoint"], prior["tokenizer_sha256"]):
        raise ValueError("Checkpoint differs from the original template study.")
    exp = Experiment(args.checkpoint, args.device)
    layers = [i for i, kind in enumerate(exp.model.config.text_config.layer_types) if kind == "full_attention"]
    source, spectrum = fit_position(collect_training_matrices(exp, layers))
    torch.testing.assert_close(spectrum, torch.tensor(prior["position_singular_values"], dtype=source.dtype),
                               rtol=1e-8, atol=1e-8)
    native, native_spectrum = fit_position(collect_training_matrices(exp, layers, prepare_case=shifted_prepare))
    increment = native.shape[0] - source.shape[0]
    if increment <= 0:
        raise ValueError("The shifted template did not expand the window.")
    padding = source.new_zeros((increment, source.shape[1]))
    aligned = torch.cat((source[:INSERT_BEFORE_ROW], padding, source[INSERT_BEFORE_ROW:]))
    absolute = torch.cat((source, padding))
    rng = torch.Generator().manual_seed(RANDOM_SEED)
    random = torch.linalg.qr(torch.randn(native.shape, generator=rng, dtype=native.dtype)).Q

    def writes(delta, code_count):
        if delta.shape[0] != native.shape[0] or code_count != 2:
            raise ValueError("Test window differs from the frozen alignment.")

        def project(basis):
            return basis @ (basis.T @ delta)

        return {"old": torch.zeros_like(delta), "full": delta,
                "per_fact_four": rank_writes.truncated(delta, 4),
                "aligned_two": project(aligned[:, :2]), "aligned_four": project(aligned),
                "absolute_four": project(absolute), "native_four": project(native),
                "random_four": project(random)}

    results = rank_writes.measure_cases(exp, layers, matched_queries(exp), TEST_CASES, DISTRACTOR,
                                       writes, prepare_case=shifted_prepare)
    return {"checkpoint": args.checkpoint.name, "tokenizer_sha256": tokenizer,
            "source_receipt_sha256": sha256(raw).hexdigest(),
            "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "device": args.device, "torch": torch.__version__, "transformers": transformers.__version__,
            "insertion": INSERTION, "insert_before_row": INSERT_BEFORE_ROW, "inserted_tokens": increment,
            "original_window_rows": source.shape[0], "shifted_window_rows": native.shape[0],
            "aligned_cosines": torch.linalg.svdvals(aligned.T @ native).tolist(),
            "absolute_cosines": torch.linalg.svdvals(absolute.T @ native).tolist(),
            "native_singular_values": native_spectrum.tolist(), "results": results}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("checkpoint", "source_receipt", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8")
