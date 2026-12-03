"""Cross sparse attention edits with recurrent-state replacement in the same request."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

import torch

from qwen_attention_code_edit import DISTRACTORS, HOLDOUT, Site, code_records, edited_cache, prepare
from qwen_attention_write_transfer import cache_delta, unchanged
from qwen_donor_free_attention import readouts, synthesis_cache
from trace_qwen_memory_edit import Experiment


def transplant_recurrent(exp, destination, source):
    for i in exp.recurrent:
        layer = destination.layers[i]
        donor = source.layers[i]
        for name in ("recurrent_states", "conv_states"):
            state = getattr(donor, name, None)
            if state is not None:
                getattr(layer, name).copy_(state)
    return destination


@torch.no_grad()
def run(args):
    raw = args.footprint.read_bytes()
    source = json.loads(raw)
    tokenizer_hash = sha256((args.checkpoint / "tokenizer.json").read_bytes()).hexdigest()
    if source["checkpoint"] != args.checkpoint.name or source["tokenizer_sha256"] != tokenizer_hash:
        raise ValueError("Frozen checkpoint or tokenizer mismatch.")
    sites = tuple(Site(r["layer"], r["head"], r["region"], tuple(r["fields"]))
                  for r in source["selected_before_pruning"])
    records = code_records(sites)
    exp = Experiment(args.checkpoint, args.device)
    rows = []
    for subject, old, new in HOLDOUT:
        case = prepare(exp, subject, old, new, DISTRACTORS[1])
        row = {"subject": subject, "old": old, "new": new}
        rows.append(row)
        if case is None:
            row["excluded"] = "tokenization"
            continue
        base, donor = [exp.prefill(tokens) for tokens in case[1]]
        row["clean"] = readouts(exp, base, case)
        if not unchanged(row["clean"], case[2][0]):
            row["excluded"] = "clean_recall"
            continue
        attention = edited_cache(exp, base, donor, [records], case[-1])
        row["attention"] = readouts(exp, attention, case)
        delta = cache_delta(base, donor, records, case[-1])
        dose = float(delta.norm())
        row["donor_norm"] = dose
        capped = delta * min(1., args.dose / max(dose, 1e-8))
        row["attention_capped"] = readouts(exp, synthesis_cache(base, records, case[-1], capped), case)
        recurrent = transplant_recurrent(exp, exp.repeat_cache(base, 1), donor)
        row["recurrent"] = readouts(exp, recurrent, case)
        combined = transplant_recurrent(exp, attention, donor)
        row["combined"] = readouts(exp, combined, case)
        row["rebuild"] = readouts(exp, donor, case)
        margins = {key: row[key]["notebook"]["first_margin"] for key in ("clean", "attention", "recurrent", "combined")}
        row["first_token_interaction_logits"] = margins["combined"] - margins["attention"] - margins["recurrent"] + margins["clean"]
        print(subject, {key: row[key]["notebook"]["exact"] for key in margins}, flush=True)
    return {"checkpoint": args.checkpoint.name, "device": args.device, "tokenizer_sha256": tokenizer_hash,
            "footprint_sha256": sha256(raw).hexdigest(), "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "attention_records": len(records), "attention_norm_cap": args.dose,
            "recurrent_layers": exp.recurrent, "rows": rows}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("footprint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dose", type=float, default=5.)
    args = parser.parse_args()
    if not isfinite(args.dose) or args.dose <= 0:
        parser.error("The attention norm cap must be positive and finite.")
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8")
