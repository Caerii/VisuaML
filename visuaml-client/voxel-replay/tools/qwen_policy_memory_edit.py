"""Test the frozen rank-one intervention on a different contextual task."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from qwen_fast_weight_lab import rank_one_arms
from qwen_memory_cases import RECALL_SUFFIX, directional, other_code
from trace_qwen_memory_edit import Experiment


ASSIGNMENTS = (
    ("Maya", "Nora", " Maya", " Nora"),
    ("Leo", "Max", " Leo", " Max"),
    ("Grace", "Iris", " Grace", " Iris"),
    ("Ben", "Alex", " Ben", " Alex"),
)
QUERY = "\nFor the North delivery in June, the approver is"


class PolicyExperiment(Experiment):
    def prepare(self, case, donor_code=None):
        a, b, old, new, code = case

        def render(person, secret):
            return (
                f"Notebook code: {secret}.\n"
                "The January policy allowed Sam to approve deliveries for the North warehouse. "
                "The policy expired on May 31. "
                "For June, Dana approves deliveries for the South warehouse. "
                f"The June policy for the North warehouse authorizes {person} to approve deliveries. "
                "The shipment in question is going to the North warehouse in June."
            )

        pa, pb = render(a, code), render(b, donor_code if donor_code is not None else code)
        before, after = self.ids(pa), self.ids(pb)
        fact, recall = self.ids(QUERY), self.ids(RECALL_SUFFIX)
        choices = [self.ids(old), self.ids(new)]
        if (
            len(before) != len(after)
            or self.ids(pa + QUERY) != before + fact
            or self.ids(pb + QUERY) != after + fact
            or self.ids(pa + RECALL_SUFFIX) != before + recall
            or any(len(ids) != 1 for ids in choices)
        ):
            return None
        return before, after, fact, recall, [ids[0] for ids in choices], self.ids(" " + code)


@torch.inference_mode()
def run(args):
    exp = PolicyExperiment(args.checkpoint, args.device)
    random = np.random.default_rng(11424)
    rows = []
    for case in directional(ASSIGNMENTS):
        if args.controls_only:
            item = exp.prepare(case, donor_code=other_code(case[4]))
            if item is None:
                result = {"case": case, "excluded": "tokenization"}
            else:
                before, after, query, _, candidates, _ = item
                result = {
                    "case": case, "recipient": exp.generate_exact(query, exp.prefill(before), [candidates[0]]),
                    "donor": exp.generate_exact(query, exp.prefill(after), [candidates[1]]),
                }
        else:
            result = rank_one_arms(exp, case, random)
        rows.append(result)
        print("policy state audit", case[:2], result.get("excluded", "measured"), flush=True)
    return {"checkpoint": args.checkpoint.name, "cases": ASSIGNMENTS, "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--controls-only", action="store_true")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf-8")
