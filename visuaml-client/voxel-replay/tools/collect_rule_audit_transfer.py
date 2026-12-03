"""Collect fresh candidate rules before consulting their audit outcomes."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import random

from bench_compile_written_rules import decision, llm_compile
from visuaml.fast_weights.boolean_rule import BooleanRule


FAMILIES = (
    ("conditional_path", lambda n, a, d: a if n else d, (
        "When the notebook matches, use the archive match as the decision. When it does not, use the dispatch match.",
        "A notebook match routes the case to the archive check. Otherwise the dispatch check decides.",
    )),
    ("majority", lambda n, a, d: sum((n, a, d)) >= 2, (
        "The case qualifies if two or more records match their required codes.",
        "Any pair of matching records is enough to qualify. A single matching record is insufficient.",
    )),
    ("dispatch_or_agreement", lambda n, a, d: d or n == a, (
        "Qualify on a dispatch match, or when the notebook and archive agree about whether they match.",
        "A dispatch match always qualifies. With a dispatch mismatch, qualify if both other records match or both fail.",
    )),
    ("all_mismatch", lambda n, a, d: not (n or a or d), (
        "Qualify only when none of the three records matches its required code.",
        "Any matching record disqualifies the case. Accept the case if all three checks fail.",
    )),
    ("dispatch_gates_disagreement", lambda n, a, d: d and n != a, (
        "The dispatch record must match. Of the notebook and archive, exactly one must match.",
        "Require a dispatch match and a disagreement between the notebook check and the archive check.",
    )),
    ("asymmetric_exception", lambda n, a, d: (n and not a) or (a and d), (
        "If the archive matches, qualify only on a dispatch match. If the archive fails, qualify on a notebook match.",
        "Two cases qualify. The notebook matches and the archive does not, or the archive and dispatch both match.",
    )),
)
SCENARIOS = (("dispatch", "send the crate", "hold the crate"),
             ("museum", "lend the exhibit", "keep the exhibit"))
CODES = ("ivory shell", "purple thread", "granite wheel", "black ribbon", "cedar stick", "golden leaf",
         "mint tea", "cobalt ink", "plum jam", "red wax", "gray tile", "pewter ring")


def fresh_cases():
    generator = random.Random(213487)
    for scenario, yes, no in SCENARIOS:
        for family, predicate, forms in FAMILIES:
            for variant, condition in enumerate(forms):
                codes = tuple(generator.sample(CODES, 3))
                label = "A" if (scenario == "dispatch") == bool(variant) else "B"
                actions = (yes, no) if label == "A" else (no, yes)
                prompt = (f"The required notebook code is {codes[0]}, the archive code is {codes[1]}, "
                          f"and the dispatch code is {codes[2]}. {condition} "
                          f"When the case qualifies, {yes}. Otherwise, {no}. "
                          f"Choose A to {actions[0]} or B to {actions[1]}.")
                expected = [decision(predicate, row, label) for row in range(8)]
                yield {"id": f"{scenario}:{family}:{variant}", "family": family, "prompt": prompt,
                       "codes": codes, "expected": expected}


def collect(args):
    script_sha = sha256(Path(__file__).read_bytes()).hexdigest()
    rows = []
    for item in fresh_cases():
        for include_example in (True, False):
            author = llm_compile(args.url, args.model, item["prompt"], "infix", include_example)
            error = None
            try:
                program = BooleanRule.compile(json.loads(author["text"] or ""), notation="infix")
            except (ValueError, TypeError) as exc:
                program, error = None, str(exc)
            rows.append({**item, "include_example": include_example, "author": author, "error": error,
                         "candidate": {"codes": program.codes, "mask": program.mask,
                                       "positive_label": program.positive_label} if program else None})
        print(args.model, item["id"], flush=True)
    return {"model": args.model, "source_sha256": script_sha, "rows": rows}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("output", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:1234/v1/chat/completions")
    args = parser.parse_args()
    args.output.write_text(json.dumps(collect(args), indent=2, allow_nan=False) + "\n", encoding="utf8")
