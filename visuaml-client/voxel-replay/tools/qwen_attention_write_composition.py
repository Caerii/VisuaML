"""Test whether independent attention-cache writes compose in one Qwen request."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import torch

from qwen_attention_code_edit import DISTRACTORS, Site, edited_cache, generate_batch
from trace_qwen_memory_edit import Experiment


FIXTURES = (
    ("red moon", "blue star", "green door", "black bird", "gold leaf"),
    ("gold leaf", "pink stone", "white cloud", "dark wood", "red moon"),
    ("light rain", "soft wind", "pink stone", "white cloud", "black bird"),
    ("bright sun", "green door", "black bird", "blue star", "silver bell"),
    ("blue star", "dark wood", "bright sun", "gold leaf", "soft wind"),
    ("black bird", "white cloud", "light rain", "silver bell", "pink stone"),
)
QUERIES = ("\nNotebook code:", "\nDelivery code:", "\nArchive code:")


def prepare(exp, fixture):
    a, b, a_new, b_new, archive = fixture
    prefix = f"Archive code: {archive}.\nNotebook code:"
    texts = [prefix + f" {left}.\nDelivery code: {right}." + DISTRACTORS[1]
             for left, right in ((a, b), (a_new, b), (a, b_new), (a_new, b_new))]
    tokens = [exp.ids(t) for t in texts]
    first = len(exp.ids(prefix))
    second = len(exp.ids(prefix + f" {a}.\nDelivery code:"))
    spans = {"notebook": slice(first, first + 2), "delivery": slice(second, second + 2), "all": slice(None)}
    expected = tuple(exp.ids(" " + word) for word in fixture)
    if len({len(ids) for ids in tokens}) != 1 or any(len(ids) != 2 for ids in expected):
        return None
    if any(exp.ids(text + query) != ids + exp.ids(query)
           for text, ids in zip(texts, tokens, strict=True) for query in QUERIES):
        return None
    if any(ids[spans["notebook"]] != expected[left] or ids[spans["delivery"]] != expected[right]
           for ids, (left, right) in zip(tokens, ((0, 1), (2, 1), (0, 3), (2, 3)), strict=True)):
        return None
    return texts, tokens, spans, expected


@torch.no_grad()
def run(args):
    raw = args.footprint.read_bytes()
    source = json.loads(raw)
    if (source["checkpoint"] != args.checkpoint.name or source["tokenizer_sha256"] !=
            sha256((args.checkpoint / "tokenizer.json").read_bytes()).hexdigest()):
        raise ValueError("Frozen checkpoint or tokenizer mismatch.")
    exp = Experiment(args.checkpoint, args.device)
    selected = source["selected_before_pruning"]
    groups = {key: tuple(Site(r["layer"], r["head"], key, tuple(r["fields"])) for r in selected)
              for key in ("notebook", "delivery")}
    probes = list(map(exp.ids, QUERIES))
    rows = []
    for fixture in FIXTURES:
        payload = prepare(exp, fixture)
        row = {"fixture": fixture}
        if payload is None:
            rows.append({**row, "excluded": "tokenization"})
            continue
        texts, tokens, spans, expected = payload
        row["texts"] = texts
        base, donor_a, donor_b, donor_joint = [exp.prefill(ids) for ids in tokens]

        def score(cache, left, right):
            return {key: generate_batch(exp, probe, exp.repeat_cache(cache, 1), expected[index], 1)[0]
                    for key, probe, index in zip(("notebook", "delivery", "archive"), probes,
                                                  (left, right, 4), strict=True)}

        row["clean"] = score(base, 0, 1)
        row["text_a"] = score(donor_a, 2, 1)
        row["text_b"] = score(donor_b, 0, 3)
        row["text_joint"] = score(donor_joint, 2, 3)
        if not all(value["exact"] for name in ("clean", "text_a", "text_b", "text_joint")
                   for value in row[name].values()):
            rows.append({**row, "excluded": "baseline_behavior"})
            continue
        a = edited_cache(exp, base, donor_a, [groups["notebook"]], spans)
        b = edited_cache(exp, base, donor_b, [groups["delivery"]], spans)
        ab = edited_cache(exp, a, donor_b, [groups["delivery"]], spans)
        ba = edited_cache(exp, b, donor_a, [groups["notebook"]], spans)
        copied_joint = edited_cache(exp, base, donor_joint, [groups["notebook"] + groups["delivery"]], spans)
        row["edit_a"] = score(a, 2, 1)
        row["edit_b"] = score(b, 0, 3)
        row["independent_ab"] = score(ab, 2, 3)
        row["independent_ba"] = score(ba, 2, 3)
        row["joint_donor_copy"] = score(copied_joint, 2, 3)
        rows.append(row)
        print(fixture, [k for k in row if k.startswith("independent") and all(x["exact"] for x in row[k].values())], flush=True)
    return {"checkpoint": args.checkpoint.name, "device": args.device, "footprint_sha256": sha256(raw).hexdigest(),
            "records_per_slot": 2 * len(selected) * 2, "rows": rows}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("footprint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8")
