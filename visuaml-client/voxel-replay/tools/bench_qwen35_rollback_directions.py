"""Fit a write's rollback response, then audit it on separate native Qwen paths."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import torch
import transformers

from bench_qwen35_boundary_bands import partitions
from bench_qwen35_boundary_dose import CASES as PRIOR_CASES
from bench_qwen35_sequential_boundary import advance, endpoint_ports, port_norms
from bench_qwen_recall_evaluation import timed
from bench_qwen_recall_shortlist import concatenate
from bench_qwen_transfer_gate import basis, patch
from qualify_qwen_recall_wordings import CANDIDATES
from qwen35_warm_chunk import retained_linear_states
from qwen_attention_code_edit import ARCHIVE, NOTEBOOK, prepare
from summarize_qwen35_boundary_bands import transfer_summary
from trace_qwen_memory_edit import Experiment


FRESH = (
    ("Mexico", "red plate", "green kite", "black bell"),
    ("India", "white cup", "brown bag", "blue fork"),
    ("Canada", "blue bowl", "orange coat", "gold scarf"),
    ("Italy", "silver key", "pink glove", "green lamp"),
)
DISTRACTOR = "\nThe baker swept the floor. The bus waited across the street."
INTERLUDES = {
    "design": "\nThe clerk counted the cups. A train passed the empty station.",
    "unseen": "\nThe gardener picked up two stones and looked for the missing shovel.",
}
CUE_TEXT = dict(zip(("target", "archive", "audit_target", "audit_archive"),
                    (NOTEBOOK, ARCHIVE, *CANDIDATES["question_and_field"]), strict=True))
ANCHOR = .875
PROBE = .125
TRUST = .25
MATCH = .5
BATCH = 6


def fixture(exp, entity, old, new, archive):
    pair = prepare(exp, entity, old, new, DISTRACTOR, archive=archive)
    if pair is None:
        return None
    texts, prefixes, (old, new), _, _, spans = pair
    answers = {"old": old, "new": new, "archive": exp.ids(" " + archive)}
    if any(len(x) != 2 for x in answers.values()) or len({x[0] for x in answers.values()}) != 3:
        return None
    cues = {key: exp.ids(text) for key, text in CUE_TEXT.items()}
    tails = {}
    for name, suffix in {"initial": "", **INTERLUDES}.items():
        extended = [exp.ids(text + suffix) for text in texts]
        tail = extended[0][len(prefixes[0]):]
        for text, base, tokens in zip(texts, prefixes, extended, strict=True):
            if tokens != base + tail or any(exp.ids(text + suffix + CUE_TEXT[k]) != tokens + v
                                             for k, v in cues.items()):
                return None
        tails[name] = tail
    return prefixes, slice(spans["code"].start, spans["distractor"].start), answers, cues, tails


def observe(exp, caches, cues, answers, version, *, warm=False):
    """Fixed logit contrasts on the intended path, and separate two-token greedy reads."""
    rows = [dict() for _ in caches]
    for start in range(0, len(caches), BATCH):
        group = caches[start:start+BATCH]
        batch = concatenate(exp, group + [group[0]] * (BATCH-len(group)))
        for label, cue in cues.items():
            target = label.endswith("target")
            gold = answers[version if target else "archive"]
            rival = answers["new" if version == "old" or not target else "old"]
            cache = exp.repeat_cache(batch, 1)
            if warm and len(cue) > 1:
                layers = [(index, exp.layers[index].linear_attn) for index in exp.recurrent]
                with retained_linear_states(layers, cache):
                    out = exp.step([cue] * BATCH, cache)
            else:
                out = exp.replay(cue, cache, BATCH)
            scores = out.logits[:, -1].float()
            first = scores.argmax(dim=-1, keepdim=True)
            teacher = exp.step([[gold[0]]] * BATCH, exp.repeat_cache(out.past_key_values, 1))
            second_scores = teacher.logits[:, -1].float()
            gaps = torch.stack((scores[:, gold[0]] - scores[:, rival[0]],
                                second_scores[:, gold[1]] - second_scores[:, rival[1]]), 1).tolist()
            if warm:
                for row, gap in zip(rows[start:start+len(group)], gaps):
                    row[label] = {"gaps": gap}
                continue
            greedy = exp.step(first, out.past_key_values).logits[:, -1].argmax(dim=-1, keepdim=True)
            tokens = torch.cat((first, greedy), 1).tolist()
            for row, gap, emitted in zip(rows[start:start+len(group)], gaps, tokens):
                row[label] = {"gaps": gap, "tokens": emitted, "exact": emitted == gold}
    return rows


def read_vector(row):
    return torch.tensor([v for item in row.values() for v in item["gaps"]], dtype=torch.float64)


def exact(row, audit=False):
    return all(value["exact"] for key, value in row.items() if audit or not key.startswith("audit_"))


def proposals(live, rollback, residue):
    """Keep first-token live scores fixed to first order in two of the arms."""
    _, singular, vectors = torch.linalg.svd(live, full_matrices=True)
    null = vectors[2:].T

    def step_in(coordinates):
        projected = rollback @ coordinates
        gram = projected.T @ projected
        ridge = .05 * gram.trace() / len(gram) + 1e-9
        step = torch.linalg.solve(gram + ridge * torch.eye(len(gram), dtype=gram.dtype), -projected.T @ residue)
        return step * min(1., TRUST / max(float(step.norm()), 1e-12))

    identity = torch.eye(4, dtype=live.dtype)
    constrained = step_in(null)
    orthogonal = torch.stack((-constrained[1], constrained[0]))
    return {"anchor": identity.new_zeros(4), "unconstrained": step_in(identity),
            "constrained": null @ constrained, "orthogonal": null @ orthogonal}, singular.tolist()


def study(exp, case, attention, band, caches):
    _, window, answers, cues, tails = case
    base, donor = caches
    original, left, right, direction, radius = basis(caches, attention, window)
    anchor = ANCHOR * direction.flatten()
    canonical = {name: cues[name] for name in ("target", "archive")}

    def patch_points(points):
        results = []
        for point in points:
            change = radius * (left @ point.reshape(2, 2) @ right)
            cache = patch(exp, base, original, attention, window, [change])
            for layer in band:
                cache.layers[layer].recurrent_states.copy_(donor.layers[layer].recurrent_states)
            results.append(cache)
        return results

    def propagate(mode, states, path):
        tail = tails[path]
        advanced = []
        for i in range(0, len(states), BATCH):
            group = states[i:i+BATCH]
            lanes = group + [group[0]] * (BATCH-len(group))
            advanced.extend(advance(exp, mode, lanes, tail)[:len(group)])
        return advanced

    def reset_all(states, clean):
        return [endpoint_ports(exp, state, clean, window, attention, band) for state in states]

    def design():
        variants = PROBE * torch.eye(4, dtype=anchor.dtype)
        states = patch_points([anchor, *(anchor+variants), *(anchor-variants)])
        before = torch.stack([read_vector(x) for x in observe(exp, states, canonical, answers, "new", warm=True)])
        clean, *advanced = propagate("warm", [base, *states], "design")
        resets = reset_all(advanced, clean)
        after = torch.stack([read_vector(x) for x in observe(exp, [clean, *resets], canonical, answers, "old", warm=True)])
        return before, after

    (before, after), design_s = timed(exp.device, design)
    live = ((before[1:5]-before[5:9]) / (2*PROBE)).T[[0, 2]]
    rollback = ((after[2:6]-after[6:10]) / (2*PROBE)).T
    shifts, live_singular = proposals(live, rollback, after[1]-after[0])
    states = patch_points([anchor + shifted for shifted in shifts.values()])
    measured = {name: {"shift": step.tolist(), "norm_fraction": float((anchor+step).norm()),
                       "predicted_residue": float((after[1]-after[0]+rollback @ step).norm())}
                for name, step in shifts.items()}

    def verify():
        edited = observe(exp, states, cues, answers, "new")
        for row, read in zip(measured.values(), edited, strict=True):
            row["live"] = read
            error = (read_vector(read) - read_vector(edited[0]))[[0, 2]].abs()
            row["matched_live"] = bool(error.max() <= MATCH)
            row["live_gap_delta"] = error.tolist()
        controls = {}
        for name in INTERLUDES:
            clean, *advanced = propagate("serial", [base, *states], name)
            resets = reset_all(advanced, clean)
            reference, *readback = observe(exp, [clean, *resets], cues, answers, "old")
            controls[name] = reference
            for row, reading, state in zip(measured.values(), readback, resets, strict=True):
                footprint = port_norms(state, clean, window, attention, band)
                if footprint["attention_window"] != 0 or footprint["late_recurrent"] != 0:
                    raise RuntimeError("Reset did not exactly restore the selected coordinates.")
                error = read_vector(reading) - read_vector(reference)
                row[name] = {"reads": reading, "canonical_residue": float(error[:4].norm()),
                             "audit_residue": float(error[4:].norm()), "footprint": footprint}
        return controls

    controls, verify_s = timed(exp.device, verify)
    return {"arms": measured, "clean_after_interlude": controls, "live_singular": live_singular,
            "design_seconds": design_s, "verify_seconds": verify_s}


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    raw = args.discovery.read_bytes()
    name = transfer_summary([json.loads(raw)])["selected"]
    exp = Experiment(args.checkpoint, args.device)
    band = partitions(exp.recurrent)[name]
    attention = [i for i, kind in enumerate(exp.model.config.text_config.layer_types) if kind == "full_attention"]
    results = []
    for selected in args.cohort:
        for entity, old, new, archive in PRIOR_CASES if selected == "prior" else FRESH:
            row = {"entity": entity, "cohort": selected, "old": old, "new": new, "archive": archive}
            results.append(row)
            case = fixture(exp, entity, old, new, archive)
            if case is None:
                row["excluded"] = "token alignment"
                continue
            prefixes, _, answers, cues, _ = case
            caches = [exp.prefill(tokens) for tokens in prefixes]
            controls = {version: observe(exp, [state], cues, answers, version)[0]
                        for version, state in zip(("old", "new"), caches, strict=True)}
            row["clean_initial"] = controls
            row["qualified"] = all(exact(read) for read in controls.values())
            if row["qualified"]:
                row["trial"] = study(exp, case, attention, band, caches)
            print(entity, row["qualified"], flush=True)
    return {"checkpoint": args.checkpoint.name, "device": str(exp.device), "torch": torch.__version__,
            "transformers": transformers.__version__, "layers": band, "attention": attention,
            "interludes": INTERLUDES, "cues": CUE_TEXT, "anchor": ANCHOR, "probe": PROBE, "trust": TRUST,
            "live_logit_tolerance": MATCH, "discovery_sha256": sha256(raw).hexdigest(),
            "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(), "results": results}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("checkpoint", "discovery", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cohort", choices=("prior", "fresh"), nargs="+", default=["prior", "fresh"])
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
