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


DEMONSTRATIONS = (
    "Archive code: brass spoon.\nNotebook code: ivory vase.\nThe country is Romania."
    "\nA dog barked outside. The rain stopped.\nNotebook code: ivory vase\nArchive code: brass spoon\n\n"
    "Archive code: wooden fork.\nNotebook code: silk tie.\nThe country is Kenya."
    "\nThe door closed. A clock struck noon.\nNotebook code: silk tie\nArchive code: wooden fork\n\n"
)


class CausalLM(Experiment):
    def __init__(self, checkpoint):
        self.device = torch.device("cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            checkpoint, local_files_only=True, dtype=torch.float32
        ).eval()


def prepend(exp, case, demonstration):
    if case is None or not demonstration:
        return case
    prefixes = []
    offsets = []
    for prefix in case["prefixes"]:
        text = exp.tokenizer.decode(prefix, clean_up_tokenization_spaces=False)
        combined = exp.ids(demonstration + text)
        offset = len(combined) - len(prefix)
        if offset <= 0 or combined[offset:] != prefix:
            return None
        prefixes.append(combined)
        offsets.append(offset)
    if offsets[0] != offsets[1]:
        return None
    window = case["window"]
    return dict(case, prefixes=prefixes, window=slice(window.start + offsets[0], window.stop + offsets[0]))


@torch.inference_mode()
def run(checkpoint, demonstrated=False):
    torch.set_num_threads(2)
    exp = CausalLM(checkpoint)
    target, archive = CANDIDATES["question_and_field"]
    wordings = {"target": NOTEBOOK, "archive": ARCHIVE, "audit_target": target, "audit_archive": archive}
    rows = []
    for entity, old, new, independent in CASES:
        fixtures = [prepend(exp, condition(exp, wordings, entity, old, new, value),
                            DEMONSTRATIONS if demonstrated else "")
                    for value in (old, independent)]
        controls = [qualify(exp, case) for case in fixtures]
        rows.append({"entity": entity, "old": old, "new": new, "distinct_archive": independent,
                     "aligned": paired_alignment(fixtures), "controls": controls})
        print(entity, [item.get("eligible", False) for item in controls], flush=True)
    return {"checkpoint": checkpoint.name, "model_type": exp.model.config.model_type,
            "device": str(exp.device), "torch": torch.__version__, "transformers": transformers.__version__,
            "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "config_sha256": sha256((checkpoint / "config.json").read_bytes()).hexdigest(),
            "wordings": wordings, "demonstrations": DEMONSTRATIONS if demonstrated else "", "results": rows}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--demonstrated", action="store_true")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint, args.demonstrated), indent=2, allow_nan=False) + "\n",
                           encoding="utf8", newline="\n")
