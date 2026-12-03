"""Run the crossed-answer intervention through a portable full-attention cache port."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import torch
import transformers

from bench_qwen_crossed_answer import CASES, DISTRACTOR, fit_qualified, qualify
from qwen_attention_code_edit import ARCHIVE, NOTEBOOK
from qualify_local_archive_transfer import CausalLM
from qualify_qwen_recall_wordings import CANDIDATES
from qualify_stable_archive_tail import stable_condition


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    exp = CausalLM(args.checkpoint)
    exp.device = torch.device(args.device)
    exp.model.to(exp.device)
    layers = list(range(exp.model.config.num_hidden_layers))
    target, archive = CANDIDATES["question_and_field"]
    wordings = {"target": NOTEBOOK, "archive": ARCHIVE, "audit_target": target, "audit_archive": archive}
    rows, fixtures = [], []
    started = perf_counter()
    for entity, old, new, independent in CASES:
        cases = [stable_condition(exp, wordings, entity, old, new, archive)
                 for archive in (old, independent)]
        controls = [qualify(exp, case) for case in cases]
        fixtures.append(cases)
        rows.append(dict(entity=entity, old=old, new=new, distinct_archive=independent, controls=controls,
                         retreat=[case["retreat"] if case else None for case in cases]))
        print("control", entity, [item.get("eligible", False) for item in controls], flush=True)
    qualification_seconds = perf_counter() - started
    fit_qualified(exp, layers, rows, fixtures)
    return {"checkpoint": args.checkpoint.name, "device": str(exp.device),
            "torch": torch.__version__, "transformers": transformers.__version__,
            "model_type": exp.model.config.model_type, "layers": layers, "wordings": wordings,
            "dtype": str(exp.model.dtype), "distractor": DISTRACTOR,
            "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "shared_runner_sha256": sha256(Path(__file__).with_name("bench_qwen_crossed_answer.py").read_bytes()).hexdigest(),
            "tokenizer_sha256": sha256((args.checkpoint / "tokenizer.json").read_bytes()).hexdigest(),
            "qualification_seconds": qualification_seconds, "results": rows}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n")
