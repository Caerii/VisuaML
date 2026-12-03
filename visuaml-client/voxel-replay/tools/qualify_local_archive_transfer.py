"""Check clean independent-record recall on a local causal language model."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from bench_qwen_crossed_answer import CASES, condition, paired_alignment, qualify
from qwen_attention_code_edit import ARCHIVE, NOTEBOOK
from qualify_qwen_recall_wordings import CANDIDATES
from trace_qwen_memory_edit import Experiment


class CausalLM(Experiment):
    def __init__(self, checkpoint):
        self.device = torch.device("cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            checkpoint, local_files_only=True, dtype=torch.float32
        ).eval()


@torch.inference_mode()
def run(checkpoint):
    torch.set_num_threads(2)
    exp = CausalLM(checkpoint)
    target, archive = CANDIDATES["question_and_field"]
    wordings = {"target": NOTEBOOK, "archive": ARCHIVE, "audit_target": target, "audit_archive": archive}
    rows = []
    for entity, old, new, independent in CASES:
        fixtures = [condition(exp, wordings, entity, old, new, value) for value in (old, independent)]
        controls = [qualify(exp, case) for case in fixtures]
        rows.append({"entity": entity, "old": old, "new": new, "distinct_archive": independent,
                     "aligned": paired_alignment(fixtures), "controls": controls})
        print(entity, [item.get("eligible", False) for item in controls], flush=True)
    return {"checkpoint": checkpoint.name, "model_type": exp.model.config.model_type,
            "device": str(exp.device), "torch": torch.__version__, "transformers": transformers.__version__,
            "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "config_sha256": sha256((checkpoint / "config.json").read_bytes()).hexdigest(),
            "wordings": wordings, "results": rows}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint), indent=2, allow_nan=False) + "\n",
                           encoding="utf8", newline="\n")
