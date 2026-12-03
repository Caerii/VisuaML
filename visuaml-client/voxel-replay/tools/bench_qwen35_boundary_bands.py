"""Factorial state transplants after the distractor, with an identity foil."""

from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import torch
import transformers

from bench_qwen_crossed_answer import greedy_reads
from bench_qwen_recall_evaluation import timed
from bench_qwen_transfer_gate import CASES, basis, condition, patch
from qualify_qwen_recall_wordings import CANDIDATES
from qwen35_warm_chunk import retained_linear_states
from qwen_attention_code_edit import ARCHIVE, NOTEBOOK, generate_from_output
from trace_qwen_memory_edit import Experiment


FOILS = ("gold watch", "white boat", "green shell", "red scarf", "white stone", "black coat",
         "yellow kite", "gold cup", "orange leaf", "brown bell", "blue hat", "white ring")
ATTENTION_DOSE = .5
BATCH = 8
BANDS = ("early", "middle", "late")


def partitions(layers):
    if not layers or len(layers) % len(BANDS):
        raise ValueError("The frozen band design requires three equally sized recurrent bands.")
    width = len(layers) // len(BANDS)
    return dict(zip(BANDS, (tuple(layers[i:i + width]) for i in range(0, len(layers), width)), strict=True))


def interventions():
    rows = []
    for attention in (False, True):
        for bits in product((False, True), repeat=len(BANDS)):
            bands = tuple(name for name, included in zip(BANDS, bits, strict=True) if included)
            rows.append((attention, "new", bands))
    rows.extend((True, "foil", bands) for bands in [(band,) for band in BANDS] + [BANDS])
    return rows


def donor_states(base, new, foil, bands):
    donors = {"new": {}, "foil": {}}
    norms = {}
    for band, layers in bands.items():
        new_energy, foil_energy = [], []
        for layer in layers:
            original = base.layers[layer].recurrent_states[0]
            desired = new.layers[layer].recurrent_states[0]
            precise = original.float()
            desired_delta = desired.float() - precise
            foil_delta = foil.layers[layer].recurrent_states[0].float() - precise
            foil_norm = foil_delta.norm()
            if float(foil_norm) == 0.:
                raise ValueError("Cannot match the dose of a zero foil direction.")
            matched = (precise + foil_delta * (desired_delta.norm() / foil_norm)).to(original)
            donors["new"][layer] = desired
            donors["foil"][layer] = matched
            new_energy.append(desired_delta.square().sum())
            foil_energy.append((matched.float() - precise).square().sum())
        norms[band] = [float(torch.stack(energy).sum().sqrt()) for energy in (new_energy, foil_energy)]
    return donors, norms


def replace_states(cache, donors, group, bands):
    for slot, (_, identity, selected) in enumerate(group):
        for band in selected:
            for layer in bands[band]:
                cache.layers[layer].recurrent_states[slot].copy_(donors[identity][layer])


def read(exp, cue, cache, count, expected, identifiers, warm):
    live = exp.repeat_cache(cache, 1)
    if warm:
        layers = [(i, exp.layers[i].linear_attn) for i in exp.recurrent]
        with retained_linear_states(layers, live):
            output = exp.step([cue] * count, live)
    else:
        output = exp.replay(cue, live, count)
    margins = output.logits[:, -1, identifiers].float().tolist()
    generations = generate_from_output(exp, output, expected, count)
    return [dict(generated, logits=values) for generated, values in zip(generations, margins, strict=True)]


def evaluate(exp, bands, case, attention_layers, caches, foil_code):
    base, donor, foil = caches
    original, left, right, direction, radius = basis((base, donor), attention_layers, case["window"])
    edited = ATTENTION_DOSE * radius * (left @ direction @ right)
    blank = torch.zeros_like(edited)
    donors, norms = donor_states(base, donor, foil, bands)
    plans = interventions()
    results = []
    old_code, archive_code = case["old"]
    new_code, _ = case["new"]
    identifiers = [old_code[0], new_code[0], foil_code[0], archive_code[0]]
    seconds = {"warm": 0., "serial": 0.}
    for start in range(0, len(plans), BATCH):
        group = plans[start:start + BATCH]
        count = len(group)
        lanes = group + [plans[0]] * (BATCH - count)
        cache = patch(exp, base, original, attention_layers, case["window"],
                      [edited if plan[0] else blank for plan in lanes])
        replace_states(cache, donors, lanes, bands)

        def evaluate_batch(warm):
            return {name: read(exp, cue, cache, BATCH, new_code if name.endswith("target") else archive_code,
                               identifiers, warm)
                    for name, cue in case["cues"].items()}

        measured = {}
        order = ("warm", "serial") if start % (2 * BATCH) == 0 else ("serial", "warm")
        for mode in order:
            measured[mode], elapsed = timed(exp.device, lambda: evaluate_batch(mode == "warm"))
            seconds[mode] += elapsed
        for pos, (attention, identity, selected) in enumerate(group):
            results.append({"attention": attention, "identity": identity, "bands": selected,
                            "reads": {name: entries[pos] for name, entries in measured["serial"].items()},
                            "warm": {name: entries[pos] for name, entries in measured["warm"].items()}})
    return {"norm_cap": radius, "conditions": results, "first_token_ids": identifiers,
            "recurrent_norms": norms, "seconds": seconds,
            "answer_ids": {"old": old_code, "new": new_code, "foil": foil_code, "archive": archive_code}}


def correctness(reads, *, audit=False):
    cues = ("target", "archive", "audit_target", "audit_archive") if audit else ("target", "archive")
    return all(reads[cue]["exact"] for cue in cues)


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    exp = Experiment(args.checkpoint, args.device)
    bands = partitions(exp.recurrent)
    attention = [i for i, kind in enumerate(exp.model.config.text_config.layer_types) if kind == "full_attention"]
    target, archive = CANDIDATES["question_and_field"]
    wordings = {"target": NOTEBOOK, "archive": ARCHIVE, "audit_target": target, "audit_archive": archive}
    results = []
    for (entity, old, new, archive), foil in zip(CASES, FOILS, strict=True):
        case = condition(exp, wordings, entity, old, new, archive)
        foil_case = condition(exp, wordings, entity, old, foil, archive)
        row = {"entity": entity, "old": old, "new": new, "archive": archive, "foil": foil}
        results.append(row)
        if case is None or foil_case is None or case["window"] != foil_case["window"]:
            row["excluded"] = "token alignment"
            continue
        gold = (case["old"], case["new"], foil_case["new"])
        if len({gold[0][0][0], gold[1][0][0], gold[2][0][0], gold[0][1][0]}) != 4:
            row["excluded"] = "shared first answer token"
            continue
        base, donor, foil_cache = [exp.prefill(ids) for ids in (*case["prefixes"], foil_case["prefixes"][1])]
        controls = {label: greedy_reads(exp, cache, case, answers)
                    for label, cache, answers in zip(("old", "new", "foil"), (base, donor, foil_cache), gold, strict=True)}
        row["controls"] = controls
        row["canonical_qualified"] = all(correctness(controls[name]) for name in ("old", "new"))
        row["audit_qualified"] = all(correctness(controls[name], audit=True) for name in ("old", "new"))
        row["foil_qualified"] = correctness(controls["foil"])
        if row["canonical_qualified"]:
            row.update(evaluate(exp, bands, case, attention, (base, donor, foil_cache), gold[2][0]))
        print(entity, row["canonical_qualified"], row["audit_qualified"], row["foil_qualified"], flush=True)
    return {"checkpoint": args.checkpoint.name, "tokenizer_sha256": sha256(
                (args.checkpoint / "tokenizer.json").read_bytes()).hexdigest(),
            "code_sha256": {name: sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                            for name in ("bench_qwen35_boundary_bands.py", "qwen35_warm_chunk.py")},
            "device": str(exp.device), "torch": torch.__version__, "transformers": transformers.__version__,
            "recurrent_bands": bands, "attention_layers": attention, "attention_dose": ATTENTION_DOSE,
            "wordings": wordings, "batch": BATCH, "results": results}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n")
