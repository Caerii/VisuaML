"""Test the frozen query/gate interaction on fresh facts at equal query length."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import torch

from bench_qwen_recall_query_gate import HEAD, LAYER, NEIGHBOR, project_step
from bench_qwen_recall_readers import before_final, score
from qwen_attention_code_edit import NOTEBOOK, Site, code_records, edited_cache, prepare
from trace_qwen_memory_edit import Experiment


CASES = (
    ("Mexico", "stone bridge", "green lamp"),
    ("Finland", "black clock", "white horse"),
    ("Denmark", "silver key", "red kite"),
    ("Belgium", "brown book", "blue fish"),
    ("Chile", "gold ring", "gray fox"),
    ("Peru", "pink shell", "black pearl"),
    ("Austria", "red boat", "green apple"),
    ("Poland", "dark room", "bright sky"),
)
DISTRACTOR = "\nThe clerk set down the ledger. Rain fell outside the station."
QUESTION = "\nWhich code does the notebook show?\nThe answer is:"
PADDING_WORDS = ("Well", "So", "Now", "Then", "Next", "Okay", "Here", "Again", "Still", "Also", "Right", "Yes")


def matched_queries(exp):
    wanted = exp.ids(QUESTION)
    for count in range(len(PADDING_WORDS) + 1):
        padding = "\n" + " ".join(PADDING_WORDS[:count]) + "." if count else ""
        cue = padding + NOTEBOOK
        if len(exp.ids(cue)) == len(wanted):
            return {"completion": cue, "question": QUESTION}
    raise RuntimeError("No equal-length completion cue in the predefined ladder.")


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    raw = args.footprint.read_bytes()
    config = json.loads(raw)
    tokenizer_hash = sha256((args.checkpoint / "tokenizer.json").read_bytes()).hexdigest()
    native_footprint = (args.checkpoint.name, tokenizer_hash) == (config["checkpoint"], config["tokenizer_sha256"])
    if not native_footprint and not args.transfer_footprint:
        raise ValueError("Checkpoint does not match the frozen footprint.")
    records = code_records(tuple(Site(r["layer"], r["head"], r["region"], tuple(r["fields"]))
                                 for r in config["selected_before_pruning"]))
    exp = Experiment(args.checkpoint, args.device)
    text_config = exp.model.config.text_config
    geometry = (text_config.num_attention_heads, text_config.num_key_value_heads, text_config.head_dim)
    footprint_geometry = (config["query_heads"], config["kv_heads"], config["head_width"])
    if geometry != footprint_geometry or any(
        text_config.layer_types[layer] != "full_attention" for layer in {LAYER, *(site.layer for site in records)}
    ):
        raise ValueError("Checkpoint does not support the frozen attention indices and head geometry.")
    texts = matched_queries(exp)
    suffixes = {name: exp.ids(text) for name, text in texts.items()}
    rows = []
    for entity, previous, updated in CASES:
        row = {"entity": entity, "old": previous, "new": updated}
        rows.append(row)
        case = prepare(exp, entity, previous, updated, DISTRACTOR)
        if case is None:
            row["excluded"] = "prefix token alignment"
            continue
        prefixes, ids, (old, target), _, _, spans = case
        if old[0] == target[0] or any(
            exp.ids(prefix + wording) != prefix_ids + suffixes[name]
            for prefix, prefix_ids in zip(prefixes, ids, strict=True)
            for name, wording in texts.items()
        ):
            row["excluded"] = "query token alignment or shared first code token"
            continue
        old_cache, corrected = (exp.prefill(prefix) for prefix in ids)
        edited = edited_cache(exp, old_cache, corrected, [records], spans)
        row["reads"] = reads = {}
        states, projections = {}, {}
        for name, suffix in suffixes.items():
            states[name] = before_final(exp, edited, suffix)
            output, projections[name] = project_step(exp, states[name], suffix[-1])
            corrected_output, _ = project_step(exp, before_final(exp, corrected, suffix), suffix[-1])
            reads[name] = {"unmodified": score(exp, output, target, old),
                           "corrected_text": score(exp, corrected_output, target, old)}
        for name, other in (("question", "completion"), ("completion", "question")):
            for arm, head, parts, source in (
                ("self", HEAD, (0, 1), name),
                ("query", HEAD, (0,), other),
                ("gate", HEAD, (1,), other),
                ("joint", HEAD, (0, 1), other),
                ("neighbor_joint", NEIGHBOR, (0, 1), other),
            ):
                output, _ = project_step(exp, states[name], suffixes[name][-1],
                                         head, projections[source], parts)
                reads[name][arm] = score(exp, output, target, old)
            if reads[name]["self"] != reads[name]["unmodified"]:
                raise RuntimeError(f"Self swap changed {entity} {name}")
        print(entity, flush=True)
    return {"checkpoint": args.checkpoint.name, "tokenizer_sha256": tokenizer_hash,
            "footprint_sha256": sha256(raw).hexdigest(), "device": args.device,
            "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "torch": torch.__version__, "layer": LAYER, "head": HEAD, "neighbor": NEIGHBOR,
            "native_footprint": native_footprint, "footprint_checkpoint": config["checkpoint"],
            "attention_geometry": geometry,
            "queries": texts, "query_tokens": suffixes, "distractor": DISTRACTOR, "results": rows}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("checkpoint", "footprint", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--transfer-footprint", action="store_true",
                        help="Apply the frozen layer and head indices to a compatible checkpoint.")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8")
