"""Replay the same typed cache admission on the local GPT-2 architecture."""

from argparse import ArgumentParser
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, GPT2LMHeadModel

from qwen_attention_code_edit import ARCHIVE, COUNTRY, NOTEBOOK, Site, generate_batch
from qwen_donor_free_attention import readouts
from qwen_typed_attention_transfer import CacheSession, as_patch
from trace_qwen_memory_edit import Experiment


class GptExperiment(Experiment):
    def __init__(self, checkpoint):
        self.device = torch.device("cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        self.model = GPT2LMHeadModel.from_pretrained(checkpoint, local_files_only=True).eval()


@torch.no_grad()
def run(checkpoint):
    torch.set_num_threads(2)
    exp = GptExperiment(checkpoint)
    prompts = ("Archive code: tall oak.\nNotebook code: blue door.\nThe country is Spain.",
               "Archive code: pink rope.\nNotebook code: silver watch.\nThe country is Canada.")
    receipt = {"checkpoint": checkpoint.name, "device": "cpu", "rows": []}
    for text in prompts:
        prefix = exp.ids(text)
        queries = tuple(exp.ids(q) for q in (NOTEBOOK, ARCHIVE, COUNTRY))
        base = exp.prefill(prefix)
        baseline = tuple(generate_batch(exp, q, exp.repeat_cache(base, 1), [0, 0], 1)[0]["tokens"]
                         for q in queries)
        case = ((text, text), (prefix, prefix), (baseline[1], baseline[0]), baseline[2],
                queries, {"first": slice(1, 2)})
        target = [baseline[0][0], (baseline[0][1] + 1) % exp.model.config.vocab_size]
        altered = (*case[:2], (baseline[1], target), *case[3:])
        records = (Site(5, 0, "first", ("values",)),)
        state = CacheSession(exp, base, records, case, checkpoint.name)
        contender = CacheSession(exp, base, records, altered, checkpoint.name)
        values = np.full((len(records), state.target.width), .025, dtype=np.float32)
        proposal = as_patch(state.target, values)
        stale = state.apply(replace(proposal, target=replace(proposal.target, revision=1)))
        malformed = state.apply(replace(proposal, values=proposal.values[:-4]))
        dimensions = state.target.width
        same = state.apply(proposal)
        attempted_write = contender.apply(as_patch(contender.target, values))
        replay = state.apply(proposal)
        assert stale["reason"] == replay["reason"] == "target_or_revision"
        assert malformed["reason"] == "format_or_shape"
        assert same["committed"] and not attempted_write["committed"]
        assert state.target.revision == 1 and contender.target.revision == 0
        assert all(read["exact"] for read in readouts(exp, base, case).values())
        receipt["rows"].append({"prefix": text, "native_storage": state.target.storage_format,
                                "width": dimensions, "candidate_norm": float(np.linalg.norm(values)),
                                "baseline_tokens": baseline, "requested_changed_tokens": target,
                                "retention_commit": same, "attempted_write": attempted_write,
                                "stale": stale, "shape": malformed, "replay": replay})
    tokenizer = checkpoint / "tokenizer.json"
    if tokenizer.exists():
        receipt["tokenizer_sha256"] = sha256(tokenizer.read_bytes()).hexdigest()
    return receipt


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2, allow_nan=False) + "\n", encoding="utf8")
