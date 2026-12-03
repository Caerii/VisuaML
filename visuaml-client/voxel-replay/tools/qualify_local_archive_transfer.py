"""Check clean independent-record recall on a local causal language model."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from bench_qwen_crossed_answer import CASES, DISTRACTOR, condition, paired_alignment, qualify
from qwen_attention_code_edit import ARCHIVE, NOTEBOOK, generate_from_output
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


def full_prompt_controls(exp, wordings, entity, old, new, archive, demonstration):
    reads = {}
    for state, code in (("old", old), ("corrected", new)):
        prefix = (f"{demonstration}Archive code: {archive}.\nNotebook code: {code}."
                  f"\nThe country is {entity}." + DISTRACTOR)
        reads[state] = {}
        for name, cue in wordings.items():
            text = prefix + cue
            prompt = exp.ids(text)
            answer = code if name.endswith("target") else archive
            joint = exp.ids(text + " " + answer)
            if joint[:len(prompt)] != prompt or len(joint) == len(prompt):
                reads[state][name] = {"exact": False, "excluded": "answer has no stable token boundary"}
            else:
                reads[state][name] = generate_from_output(
                    exp, exp.step([prompt]), joint[len(prompt):]
                )[0]
    return dict(reads, mode="full_prompt",
                eligible=all(read["exact"] for state in reads.values() for read in state.values()))


@torch.inference_mode()
def run(checkpoint, demonstrated=False, full_fallback=False):
    torch.set_num_threads(2)
    exp = CausalLM(checkpoint)
    target, archive = CANDIDATES["question_and_field"]
    wordings = {"target": NOTEBOOK, "archive": ARCHIVE, "audit_target": target, "audit_archive": archive}
    rows = []
    for entity, old, new, independent in CASES:
        demonstration = DEMONSTRATIONS if demonstrated else ""
        archives = (old, independent)
        fixtures = [prepend(exp, condition(exp, wordings, entity, old, new, value), demonstration)
                    for value in archives]
        controls = [full_prompt_controls(exp, wordings, entity, old, new, archive, demonstration)
                    if case is None and full_fallback else qualify(exp, case)
                    for archive, case in zip(archives, fixtures, strict=True)]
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
    parser.add_argument("--full-fallback", action="store_true")
    args = parser.parse_args()
    receipt = run(args.checkpoint, args.demonstrated, args.full_fallback)
    args.output.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n",
                           encoding="utf8", newline="\n")
