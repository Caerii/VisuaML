"""Replay a second boundary edit and an inverse on a previously edited live cache."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import torch
import transformers

from bench_qwen2b_rank_writes import cache_matrix
from bench_qwen35_boundary_bands import partitions
from bench_qwen_recall_evaluation import timed
from bench_qwen_recall_shortlist import concatenate
from bench_qwen_transfer_gate import basis, patch
from qwen35_warm_chunk import retained_linear_states
from qwen_attention_code_edit import ARCHIVE, NOTEBOOK, generate_from_output, prepare
from qualify_qwen_recall_wordings import CANDIDATES
from summarize_qwen35_boundary_bands import transfer_summary
from trace_qwen_memory_edit import Experiment


CASES = (
    ("Austria", "brown key", "blue lamp", "red scarf", "white cup"),
    ("Brazil", "pink bowl", "gold glove", "black book", "silver ring"),
    ("Estonia", "silver cup", "green ball", "orange leaf", "purple shell"),
    ("France", "black spoon", "yellow coat", "white lamp", "blue book"),
    ("Hungary", "blue scarf", "orange rope", "pink glove", "brown plate"),
    ("Japan", "white cup", "black hat", "gold watch", "green coat"),
    ("Poland", "red bowl", "gray lamp", "blue kite", "yellow plate"),
    ("Spain", "green lamp", "silver hat", "brown cup", "red key"),
)
FIRST = "\nThe baker swept the floor. The bus waited across the street."
SECOND = "\nA courier rang the doorbell. The clerk checked the calendar and closed the window."
DOSES = (.625, .875)
BATCH = 8


def prepare_case(exp, wordings, entity, old, middle, final, archive):
    first = prepare(exp, entity, old, middle, FIRST, archive=archive)
    last = prepare(exp, entity, old, final, FIRST, archive=archive)
    if first is None or last is None or first[-1] != last[-1] or first[1][0] != last[1][0]:
        return None
    texts = (*first[0], last[0][1])
    prefixes = (*first[1], last[1][1])
    after = [exp.ids(text + SECOND) for text in texts]
    if any(extended[:len(base)] != base for extended, base in zip(after, prefixes, strict=True)):
        return None
    tails = [extended[len(base):] for extended, base in zip(after, prefixes, strict=True)]
    if not tails[0] or any(tail != tails[0] for tail in tails[1:]):
        return None
    cues = {label: exp.ids(text) for label, text in wordings.items()}
    if any(exp.ids(text + suffix + wordings[label]) != tokens + cue
           for suffix, versions in (("", prefixes), (SECOND, after))
           for text, tokens in zip(texts, versions, strict=True) for label, cue in cues.items()):
        return None
    archived = exp.ids(" " + archive)
    answers = dict(zip(("old", "middle", "final"), (*first[2], last[2][1]), strict=True))
    if len(archived) != 2 or len({tuple(ids) for ids in (*answers.values(), archived)}) != 4:
        return None
    spans = first[-1]
    return dict(prefixes=prefixes, tail=tails[0], cues=cues, answers=answers, archive=archived,
                window=slice(spans["code"].start, spans["distractor"].start))


def read_many(exp, candidates, case):
    """Score multiple cache histories in matched, padded serial batches."""
    items = list(candidates.items())
    output = {name: {} for name, _ in items}
    for start in range(0, len(items), BATCH):
        group = items[start:start + BATCH]
        lanes = group + [group[0]] * (BATCH - len(group))
        batch = concatenate(exp, [value[0] for _, value in lanes])
        for name, cue in case["cues"].items():
            gold = [case["answers"][version] if name.endswith("target") else case["archive"]
                    for _, (_, version) in lanes]
            model_output = exp.replay(cue, exp.repeat_cache(batch, 1), BATCH)
            logits = model_output.logits[:, -1].float()
            values, ids = logits.topk(2, dim=-1)
            indices = torch.tensor([answer[0] for answer in gold], device=logits.device)
            margins = logits.gather(1, indices[:, None]).squeeze(1) - torch.where(
                ids[:, 0] == indices, values[:, 1], values[:, 0]
            )
            reads = generate_from_output(exp, model_output, gold[0])
            for row, ((key, _), readout, margin) in enumerate(zip(group, reads, margins.tolist())):
                output[key][name] = {"tokens": readout["tokens"], "exact": readout["tokens"] == gold[row],
                                     "first_margin": margin}
    return output


def complete(reads, audited=False):
    names = ("target", "archive", "audit_target", "audit_archive") if audited else ("target", "archive")
    return all(reads[name]["exact"] for name in names)


def state_change(exp, cache, old_ref, new_ref, window, layers, write, band=(), *, reset=False):
    original = cache_matrix(cache, layers, window).cpu().double()
    result = patch(exp, cache, original, layers, window, [write])
    for index in band:
        dest = result.layers[index].recurrent_states
        old = old_ref.layers[index].recurrent_states
        new = new_ref.layers[index].recurrent_states
        if reset:
            dest.copy_(new)
        else:
            dest.copy_(dest.float() + (new.float() - old.float()))
    return result


def endpoint_ports(exp, base, donor, window, attention, band):
    """Copy the same terminal edited ports into a different live history."""
    raw = cache_matrix(base, attention, window).cpu().double()
    target = cache_matrix(donor, attention, window).cpu().double()
    out = patch(exp, base, raw, attention, window, [(target - raw).flatten(1)])
    for layer in band:
        out.layers[layer].recurrent_states.copy_(donor.layers[layer].recurrent_states)
    return out


def port_norms(left, right, window, attention, band):
    """Measure edited ports and persistent state outside them separately."""
    terms = {"attention_window": [], "other_attention": [], "late_recurrent": [],
             "other_recurrent": [], "convolution": []}
    stop = window.stop
    for index, (a, b) in enumerate(zip(left.layers, right.layers, strict=True)):
        if index in attention:
            for field in ("keys", "values"):
                diff = getattr(a, field).float() - getattr(b, field).float()
                terms["attention_window"].append(diff[:, :, window, :].square().sum())
                terms["other_attention"].extend(
                    (diff[:, :, :window.start, :].square().sum(), diff[:, :, stop:, :].square().sum())
                )
        if getattr(a, "recurrent_states", None) is not None:
            name = "late_recurrent" if index in band else "other_recurrent"
            terms[name].append((a.recurrent_states.float() - b.recurrent_states.float()).square().sum())
        if getattr(a, "conv_states", None) is not None:
            terms["convolution"].append((a.conv_states.float() - b.conv_states.float()).square().sum())
    return {name: float(torch.stack(values).sum().sqrt()) if values else 0. for name, values in terms.items()}


def advance(exp, mode, candidates, tail):
    joined = concatenate(exp, candidates)
    if mode == "warm":
        layers = [(index, exp.layers[index].linear_attn) for index in exp.recurrent]
        with retained_linear_states(layers, joined):
            after = exp.step([tail] * len(candidates), joined).past_key_values
    else:
        after = exp.replay(tail, joined, len(candidates)).past_key_values
    result = []
    for index in range(len(candidates)):
        single = exp.repeat_cache(after, 1)
        single.reorder_cache(torch.tensor([index], device=exp.device))
        result.append(single)
    return result


def attention_delta(a, b, attention, window):
    _, left, right, direction, norm = basis((a, b), attention, window)
    return norm * (left @ direction @ right)


def experiment(exp, case, attention, band, initial, later, qualifies):
    window = case["window"]
    a, b, _ = initial
    a1, b1, c1 = later
    ab = attention_delta(a, b, attention, window)
    bc = attention_delta(b1, c1, attention, window)
    ac = attention_delta(a1, c1, attention, window)
    named = [(dose, bool(restored)) for dose in DOSES for restored in (False, True)]
    first = [state_change(exp, a, a, b, window, attention, dose * ab, band if restored else (), reset=True)
             for dose, restored in named]
    first_reads = read_many(exp, {f"{dose}/{restored}": (cache, "middle")
                                  for (dose, restored), cache in zip(named, first, strict=True)}, case)
    advanced, serial_seconds = timed(exp.device, lambda: advance(exp, "serial", first, case["tail"]))
    accelerated, warm_seconds = timed(exp.device, lambda: advance(exp, "warm", first, case["tail"]))
    carried = read_many(exp, {f"{dose}/{restored}": (cache, "middle")
                             for (dose, restored), cache in zip(named, advanced, strict=True)}, case)
    changes, rollbacks, footprint = {}, {}, {}
    for index, dose in enumerate(DOSES):
        kv, combined = advanced[2*index:2*index+2]
        warm_combined = accelerated[2*index+1]
        tweak = dose * bc
        seq = state_change(exp, combined, b1, c1, window, attention, tweak, band)
        arms = {
            "kv_sequential": state_change(exp, kv, b1, c1, window, attention, tweak),
            "band_sequential": seq,
            "band_sequential_warm": state_change(exp, warm_combined, b1, c1, window, attention, tweak, band),
            "band_refresh": state_change(exp, combined, b1, c1, window, attention, tweak, band, reset=True),
            "kv_direct": state_change(exp, a1, a1, c1, window, attention, dose * ac),
            "band_direct": state_change(exp, a1, a1, c1, window, attention, dose * ac, band, reset=True),
            "endpoint_ports_only": endpoint_ports(exp, a1, seq, window, attention, band),
        }
        inverse = {
            "kv_inverse": state_change(exp, kv, b1, a1, window, attention, -dose * ab),
            "band_inverse": state_change(exp, combined, b1, a1, window, attention, -dose * ab, band),
            "exact_port_reset": endpoint_ports(exp, combined, a1, window, attention, band),
        }
        changes.update({f"{dose}/{name}": (cache, "final") for name, cache in arms.items()})
        rollbacks.update({f"{dose}/{name}": (cache, "old") for name, cache in inverse.items()})
        footprint[str(dose)] = {
            "sequential_vs_endpoint": port_norms(arms["endpoint_ports_only"], seq, window, attention, band),
            "reset_vs_clean": port_norms(a1, inverse["exact_port_reset"], window, attention, band),
            "inverse_vs_clean": port_norms(a1, inverse["band_inverse"], window, attention, band),
        }
        if any(footprint[str(dose)][name][port] != 0.
               for name in ("sequential_vs_endpoint", "reset_vs_clean")
               for port in ("attention_window", "late_recurrent")):
            raise RuntimeError("Endpoint control failed to match its copied cache ports.")
    return dict(qualifies, first=first_reads, carried=carried, footprints=footprint,
                second=read_many(exp, changes, case), rollback=read_many(exp, rollbacks, case),
                serial_interlude_seconds=serial_seconds, warm_interlude_seconds=warm_seconds)


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    raw = args.discovery.read_bytes()
    band_name = transfer_summary([json.loads(raw)])["selected"]
    if band_name is None:
        raise ValueError("The discovery receipt did not select a recurrent band.")
    exp = Experiment(args.checkpoint, args.device)
    attention = [i for i, kind in enumerate(exp.model.config.text_config.layer_types) if kind == "full_attention"]
    band = partitions(exp.recurrent)[band_name]
    target, archive = CANDIDATES["question_and_field"]
    wordings = {"target": NOTEBOOK, "archive": ARCHIVE, "audit_target": target, "audit_archive": archive}
    results = []
    for entity, old, middle, final, archive in CASES:
        case = prepare_case(exp, wordings, entity, old, middle, final, archive)
        row = {"entity": entity, "versions": [old, middle, final], "archive": archive}
        results.append(row)
        if case is None:
            row["excluded"] = "token alignment"
            print(entity, "unaligned", flush=True)
            continue
        initial = [exp.prefill(ids) for ids in case["prefixes"]]
        later = advance(exp, "serial", initial, case["tail"])
        control_a = read_many(exp, {name: (cache, name) for name, cache in
                                   zip(("old", "middle"), initial[:2], strict=True)}, case)
        control_b = read_many(exp, {name: (cache, name) for name, cache in
                                   zip(("old", "middle", "final"), later, strict=True)}, case)
        controls = [*control_a.values(), *control_b.values()]
        qualifies = {"canonical_qualified": all(complete(x) for x in controls),
                     "audit_qualified": all(complete(x, audited=True) for x in controls)}
        row.update(controls={"before": control_a, "after": control_b}, **qualifies)
        if qualifies["canonical_qualified"]:
            row["measurement"] = experiment(exp, case, attention, band, initial, later, qualifies)
        print(entity, row["canonical_qualified"], row["audit_qualified"], flush=True)
    return {"checkpoint": args.checkpoint.name, "device": str(exp.device), "torch": torch.__version__,
            "transformers": transformers.__version__, "layers": band, "band": band_name,
            "doses": DOSES, "wordings": wordings, "first_distractor": FIRST, "second_distractor": SECOND,
            "discovery_sha256": sha256(raw).hexdigest(),
            "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(), "results": results}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("checkpoint", "discovery", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n")
