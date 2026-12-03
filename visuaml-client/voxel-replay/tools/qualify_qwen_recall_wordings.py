"""Select a paraphrase on control-only development cases and qualify it on fresh facts."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import torch
import transformers

from qwen_attention_code_edit import ARCHIVE, DISCOVERY, NOTEBOOK, generate_batch, prepare
from trace_qwen_memory_edit import Experiment


CANDIDATES = {
    "record": ("\nCode in the notebook:", "\nCode in the archive:"),
    "field": ("\nNotebook access code:", "\nArchive access code:"),
    "statement": ("\nThe code written in the notebook is:", "\nThe code stored in the archive is:"),
    "question_and_field": ("\nWhich code is in the notebook?\nNotebook code:",
                           "\nWhich code is in the archive?\nArchive code:"),
}
FOLLOWUP = (
    ("Estonia", "orange mug", "silver spoon"),
    ("Thailand", "purple scarf", "green seal"),
    ("Uruguay", "brown scarf", "white book"),
    ("Cameroon", "blue plate", "red candle"),
)
DISTRACTOR = "\nA gardener locked the shed. The radio played upstairs."
MIN_DEVELOPMENT = 3
MIN_HOLDOUT = 3


def evaluate(exp, cases, families):
    rows = []
    for entity, old, new in cases:
        result = {"entity": entity, "old": old, "new": new}
        rows.append(result)
        case = prepare(exp, entity, old, new, DISTRACTOR)
        if case is None:
            result["excluded"] = "prefix alignment"
            continue
        texts, prefixes, (old_code, new_code), _, _, _ = case
        old_cache, corrected = (exp.prefill(tokens) for tokens in prefixes)
        outputs = {}
        for name, (target, guard) in families.items():
            target_ids, guard_ids = exp.ids(target), exp.ids(guard)
            if (any(exp.ids(text + target) != ids + target_ids
                    for text, ids in zip(texts, prefixes, strict=True))
                    or exp.ids(texts[0] + guard) != prefixes[0] + guard_ids):
                outputs[name] = {"excluded": "cue alignment"}
                continue
            outputs[name] = {
                "original_target": generate_batch(exp, target_ids, exp.repeat_cache(old_cache, 1), old_code, 1)[0],
                "corrected_target": generate_batch(exp, target_ids, exp.repeat_cache(corrected, 1), new_code, 1)[0],
                "original_guard": generate_batch(exp, guard_ids, exp.repeat_cache(old_cache, 1), old_code, 1)[0],
            }
        result["outputs"] = outputs
        print(entity, flush=True)
    return rows


def score(rows, families):
    checks = ("original_target", "corrected_target", "original_guard")
    return {name: sum(all(row["outputs"][name].get(check, {}).get("exact", False) for check in checks)
                      for row in rows if "outputs" in row)
            for name in families}


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    exp = Experiment(args.checkpoint, args.device)
    families = dict(canonical=(NOTEBOOK, ARCHIVE), **CANDIDATES)
    development = evaluate(exp, DISCOVERY, families)
    scores = score(development, families)
    winner = max(CANDIDATES, key=scores.__getitem__)
    selected = winner if scores[winner] >= MIN_DEVELOPMENT else None
    held_families = {"canonical": families["canonical"]}
    if selected:
        held_families[selected] = families[selected]
    holdout = evaluate(exp, FOLLOWUP, held_families)
    holdout_scores = score(holdout, held_families)
    return {"checkpoint": args.checkpoint.name, "device": str(exp.device),
            "tokenizer_sha256": sha256((args.checkpoint / "tokenizer.json").read_bytes()).hexdigest(),
            "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "torch": torch.__version__, "transformers": transformers.__version__,
            "distractor": DISTRACTOR, "families": families, "selected": selected,
            "development_minimum": MIN_DEVELOPMENT, "development_scores": scores,
            "holdout_minimum": MIN_HOLDOUT, "holdout_scores": holdout_scores,
            "qualified": bool(selected and holdout_scores[selected] >= MIN_HOLDOUT),
            "development": development, "holdout": holdout}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8")
