"""Qualify cache windows when a recall cue retokenizes the transcript boundary."""

from argparse import ArgumentParser
from hashlib import sha256
from itertools import takewhile
import json
from pathlib import Path

import torch

from bench_qwen_crossed_answer import CASES, DISTRACTOR, paired_alignment, qualify
from qualify_local_archive_transfer import CausalLM
from qwen_attention_code_edit import ARCHIVE, NOTEBOOK
from qualify_qwen_recall_wordings import CANDIDATES


def stable_condition(exp, wordings, entity, old, new, archive):
    stem = f"Archive code: {archive}.\nNotebook code:"
    ends = [f"{stem} {code}.\nThe country is {entity}." for code in (old, new)]
    texts = [record + DISTRACTOR for record in ends]
    prompts = [{name: exp.ids(text + cue) for name, cue in wordings.items()} for text in texts]
    cut = min(sum(1 for _ in takewhile(lambda values: len(set(values)) == 1,
                                      zip(exp.ids(text), *group.values())))
              for text, group in zip(texts, prompts, strict=True))
    prefixes = [next(iter(group.values()))[:cut] for group in prompts]
    suffixes = [{name: ids[cut:] for name, ids in group.items()} for group in prompts]
    if suffixes[0] != suffixes[1] or any(not cue for cue in suffixes[0].values()):
        return None
    spans = []
    for index, code in enumerate((old, new)):
        encoded = exp.tokenizer(texts[index] + next(iter(wordings.values())),
                                add_special_tokens=False, return_offsets_mapping=True)
        offsets = encoded["offset_mapping"]
        start = next(i for i, (_, stop) in enumerate(offsets) if stop > len(stem))
        code_end = next(i for i, (first, _) in enumerate(offsets) if first >= len(stem) + 1 + len(code))
        window_end = next(i for i, (_, stop) in enumerate(offsets) if stop > len(ends[index]))
        if not start < code_end <= window_end <= cut:
            return None
        spans.append((start, code_end, window_end))
        for name, cue in wordings.items():
            value = code if name.endswith("target") else archive
            if exp.ids(texts[index] + cue + " " + value) != prompts[index][name] + exp.ids(" " + value):
                return None
    if spans[0] != spans[1]:
        return None
    start, code_end, window_end = spans[0]
    changed = [i for i, (a, b) in enumerate(zip(*prefixes, strict=True)) if a != b]
    if not changed or any(i < start or i >= code_end for i in changed):
        return None
    archive_ids = exp.ids(" " + archive)
    return {"prefixes": prefixes, "window": slice(start, window_end), "cues": suffixes[0],
            "old": (exp.ids(" " + old), archive_ids), "new": (exp.ids(" " + new), archive_ids),
            "retreat": [len(exp.ids(text)) - cut for text in texts]}


@torch.inference_mode()
def run(checkpoint):
    torch.set_num_threads(2)
    exp = CausalLM(checkpoint)
    target, archive = CANDIDATES["question_and_field"]
    wordings = {"target": NOTEBOOK, "archive": ARCHIVE, "audit_target": target, "audit_archive": archive}
    rows = []
    for entity, old, new, independent in CASES:
        conditions = [stable_condition(exp, wordings, entity, old, new, archive)
                      for archive in (old, independent)]
        controls = [qualify(exp, condition) for condition in conditions]
        rows.append({"entity": entity, "aligned": paired_alignment(conditions),
                     "retreat": [condition["retreat"] if condition else None for condition in conditions],
                     "controls": controls})
        print(entity, [item.get("eligible", False) for item in controls], flush=True)
    return {"checkpoint": checkpoint.name, "model_type": exp.model.config.model_type,
            "wordings": wordings, "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "config_sha256": sha256((checkpoint / "config.json").read_bytes()).hexdigest(), "results": rows}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2, allow_nan=False) + "\n",
                           encoding="utf8", newline="\n")
