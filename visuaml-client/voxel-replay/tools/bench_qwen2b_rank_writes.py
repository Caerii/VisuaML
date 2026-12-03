"""Compare global and causally partitioned cache writes at matched rank."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import torch
import transformers

from bench_qwen_recall_fresh import matched_queries
from qwen_attention_code_edit import generate_batch, prepare
from trace_qwen_memory_edit import Experiment


CASES = (
    ("Egypt", "blue lamp", "gold coin"),
    ("Kenya", "white dove", "red drum"),
    ("India", "green leaf", "black cat"),
    ("Nepal", "silver cup", "orange hat"),
    ("Morocco", "gray stone", "blue glass"),
    ("Turkey", "red brick", "white rose"),
    ("Romania", "brown desk", "pink ribbon"),
    ("Iceland", "black fish", "green roof"),
)
DISTRACTOR = "\nThe porter closed the window. A wagon stopped outside the inn."


def cache_matrix(cache, layers, span):
    return torch.stack([getattr(cache.layers[layer], field)[0, :, span, :].transpose(0, 1)
                        for layer in layers for field in ("keys", "values")], dim=1)


def truncated(matrix, rank):
    left, singular, right = torch.linalg.svd(matrix, full_matrices=False)
    return (left[:, :rank] * singular[:rank]) @ right[:rank]


def proposals(delta, code_count):
    top_two = truncated(delta, 2)
    partitioned = torch.cat((truncated(delta[:code_count], 1), truncated(delta[code_count:], 1)))
    code_only = torch.zeros_like(delta)
    code_only[:code_count] = delta[:code_count]
    return {"old": torch.zeros_like(delta), "full_window": delta, "code_only": code_only,
            "global_rank_one": truncated(delta, 1), "global_rank_two": top_two,
            "global_rank_two_matched_norm": top_two * (partitioned.norm() / top_two.norm().clamp_min(1e-30)),
            "partitioned_rank_two": partitioned}


@torch.inference_mode()
def measure_cases(exp, layers, wordings, cases, distractor, build_writes, *, prepare_case=prepare):
    queries = {name: exp.ids(text) for name, text in wordings.items()}
    rows = []
    for entity, previous, updated in cases:
        row = {"entity": entity, "old": previous, "new": updated}
        rows.append(row)
        case = prepare_case(exp, entity, previous, updated, distractor)
        if case is None:
            row["excluded"] = "prefix token alignment"
            continue
        texts, ids, (old, target), country, (_, archive, country_q), spans = case
        if any(exp.ids(text + wording) != prefix + queries[name]
               for text, prefix in zip(texts, ids, strict=True)
               for name, wording in wordings.items()):
            row["excluded"] = "question token alignment"
            continue
        window = slice(spans["code"].start, spans["distractor"].start)
        code_count = spans["code"].stop - spans["code"].start
        base, donor = (exp.prefill(prefix) for prefix in ids)
        original = cache_matrix(base, layers, window).cpu().double()
        desired = cache_matrix(donor, layers, window).cpu().double()
        delta = (desired - original).flatten(1)
        writes = build_writes(delta, code_count)
        batch = exp.repeat_cache(base, len(writes))
        for index, write in enumerate(writes.values()):
            patch = original + write.reshape_as(original)
            for layer_index, layer in enumerate(layers):
                for offset, field in enumerate(("keys", "values")):
                    dest = getattr(batch.layers[layer], field)[index, :, window, :]
                    dest.copy_(patch[:, 2 * layer_index + offset].transpose(0, 1).to(dest))
        outputs = {name: {} for name in (*writes, "corrected_text")}
        for probe, query, answer in (
            ("completion", queries["completion"], target), ("question", queries["question"], target),
            ("archive", archive, old), ("country", country_q, country),
        ):
            results = generate_batch(exp, query, exp.repeat_cache(batch, 1), answer, len(writes))
            for name, result in zip(writes, results, strict=True):
                outputs[name][probe] = result
            outputs["corrected_text"][probe] = generate_batch(
                exp, query, exp.repeat_cache(donor, 1), answer, 1
            )[0]
        row.update(outputs=outputs, shape=list(delta.shape), window=[window.start, window.stop],
                   singular_values=torch.linalg.svdvals(delta).tolist(),
                   writes={name: {"matrix_rank": int(torch.linalg.matrix_rank(write)),
                                  "norm": float(write.norm()), "error": float((write - delta).norm())}
                           for name, write in writes.items()})
        print(entity, flush=True)
    return rows


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    raw = args.prior.read_bytes()
    prior = json.loads(raw)
    tokenizer = sha256((args.checkpoint / "tokenizer.json").read_bytes()).hexdigest()
    if (args.checkpoint.name, tokenizer) != (prior["checkpoint"], prior["tokenizer_sha256"]):
        raise ValueError("Checkpoint differs from position discovery.")
    exp = Experiment(args.checkpoint, args.device)
    layers = prior["attention_layers"]
    wordings = matched_queries(exp)
    rows = measure_cases(exp, layers, wordings, CASES, DISTRACTOR, proposals)
    return {"checkpoint": args.checkpoint.name, "tokenizer_sha256": tokenizer,
            "prior_sha256": sha256(raw).hexdigest(),
            "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "device": args.device, "torch": torch.__version__, "transformers": transformers.__version__,
            "queries": wordings, "distractor": DISTRACTOR, "results": rows}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("checkpoint", "prior", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8")
