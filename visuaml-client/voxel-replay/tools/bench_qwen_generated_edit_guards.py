"""Cross Qwen cache state with self-generated and exchanged continuations."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import torch
import transformers

from qwen_attention_code_edit import prepare
from qwen_cache_address_followup import load_version
from qwen_donor_free_attention import readouts
from qwen_reversible_attention import DISTRACTOR
from trace_qwen_memory_edit import Experiment


CUES = {
    "notebook": "\nNotebook code:",
    "archive": "\nArchive code:",
    "inventory": "\nThe inventory entry reads:",
    "followup": "\nAfter the letter arrived, the clerk",
}
HORIZONS = (0, 2, 8)
ARMS = ("clean", "edited", "rebuilt")


def greedy_bridge(exp, cache, cue):
    """Return emitted tokens up to the fixed token budget or native EOS."""
    result = exp.replay(cue, exp.repeat_cache(cache, 1))
    eos = exp.model.generation_config.eos_token_id
    stops = {eos} if isinstance(eos, int) else set(eos or ())
    tokens = []
    for i in range(max(HORIZONS)):
        token = result.logits[0, -1].argmax().item()
        tokens.append(token)
        if token in stops or i + 1 == max(HORIZONS):
            return tokens
        result = exp.step([[token]], result.past_key_values)
    return tokens


def continuations(exp, cache, cue, sources, case):
    """Branch one cued cache over forced tokens, sharing common probe prefixes."""
    cued = exp.replay(cue, exp.repeat_cache(cache, 1)).past_key_values
    seen = {}
    by_source = {}
    for name, bridge in sources.items():
        by_source[name] = {}
        for length in HORIZONS:
            tokens = tuple(bridge[:length])
            if tokens not in seen:
                prefix = cued
                if tokens:
                    prefix = exp.replay(tokens, exp.repeat_cache(cued, 1)).past_key_values
                seen[tokens] = readouts(exp, prefix, case)
            by_source[name][str(length)] = seen[tokens]
    return by_source


def joint(row):
    return all(read["exact"] for read in row.values())


def counts(rows):
    def count(probes):
        return {"n": len(probes),
                **{label: sum(probe[label]["exact"] for probe in probes)
                   for label in ("notebook", "archive", "country")},
                "joint": sum(joint(probe) for probe in probes)}

    return {str(n): {
        "first_two_tokens_differ": sum(row["bridges"]["clean"]["tokens"][:2] !=
                                       row["bridges"]["edited"]["tokens"][:2] for row in rows),
        "tokens_differ_at_horizon": sum(row["bridges"]["clean"]["tokens"][:n] !=
                                        row["bridges"]["edited"]["tokens"][:n] for row in rows),
        "matrix": {cache: {source: count([row["probes"][cache][source][str(n)] for row in rows])
                           for source in ARMS} for cache in ARMS},
    } for n in HORIZONS}


@torch.no_grad()
def run(args):
    started = perf_counter()
    receipt = json.loads(args.receipt.read_bytes())
    sweep = {row["subject"]: row for row in json.loads(args.sweep.read_bytes())["rows"]}
    tokenizer = sha256((args.checkpoint / "tokenizer.json").read_bytes()).hexdigest()
    if (args.checkpoint.name, tokenizer) != (receipt["checkpoint"], receipt["tokenizer_sha256"]):
        raise ValueError("Saved cache and native Qwen checkpoint identities differ.")
    exp = Experiment(args.checkpoint, args.device)
    rows, immediate = [], {}
    for row in receipt["rows"]:
        subject = row["subject"]
        meta = sweep[subject]
        case = prepare(exp, subject, meta["original"], meta["requested"], DISTRACTOR)
        if case is None:
            raise ValueError(f"Token boundaries changed for {subject}.")
        caches = {"clean": load_version(args, exp, row, tokenizer, 0),
                  "edited": load_version(args, exp, row, tokenizer, 1),
                  "rebuilt": exp.prefill(case[1][1])}
        immediate[subject] = {name: readouts(exp, cache, case) for name, cache in caches.items()}
        for kind, text in CUES.items():
            tic = perf_counter()
            cue = exp.ids(text)
            bridges = {name: greedy_bridge(exp, cache, cue) for name, cache in caches.items()}
            probes = {name: continuations(exp, cache, cue, bridges, case)
                      for name, cache in caches.items()}
            rows.append({"subject": subject, "cue": kind,
                         "bridges": {name: {"tokens": ids, "text": exp.tokenizer.decode(ids)}
                                     for name, ids in bridges.items()},
                         "probes": probes, "seconds": perf_counter() - tic})
            print(subject, kind, {k: (exp.tokenizer.decode(v), joint(probes[k][k]["8"]))
                                  for k, v in bridges.items()}, flush=True)
    return {"checkpoint": args.checkpoint.name, "tokenizer_sha256": tokenizer,
            "input_sha256": {name: sha256(getattr(args, name).read_bytes()).hexdigest()
                             for name in ("receipt", "sweep")},
            "tool_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "runtime": {"torch": torch.__version__, "transformers": transformers.__version__,
                        "device": str(exp.device), "seconds": perf_counter() - started},
            "cues": CUES, "horizons": HORIZONS, "immediate": immediate,
            "totals": counts(rows), "rows": rows}


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for arg in ("checkpoint", "receipt", "registry", "sweep", "output"):
        cli.add_argument(arg, type=Path)
    cli.add_argument("--device", default="cuda")
    args = cli.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8")
