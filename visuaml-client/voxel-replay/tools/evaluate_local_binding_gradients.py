"""Measure prompt-specific causal directions and an exact cached suffix replay."""
from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch

from evaluate_local_binding_interactions import (
    BATCH, LABEL, MODELS, OUT as PREVIOUS, Probe, causal_scores, donor_arms, quartets, role_basis, slice_encoding,
)
from residual_suffix import capture_suffix

OUT = Path(__file__).resolve().parents[1] / "evidence" / "local-binding-gradients.json"
GRID = (0., .25, .5, .75, 1.)
EPS = 1e-12


def unit(direction):
    return direction / torch.clamp_min(direction.norm(dim=1, keepdim=True), EPS)


def capped_projection(delta, direction, budget):
    along = (delta*direction).sum(dim=1, keepdim=True)
    return torch.clamp(along, min=-budget, max=budget)*direction


def summarize_error(predicted, actual):
    return {"mean_absolute_error": float((predicted - actual).abs().mean()),
            "mean_absolute_predicted": float(predicted.abs().mean())}


def measured_ns(call, count):
    call()
    durations = []
    for _ in range(count):
        start = perf_counter_ns()
        call()
        durations.append(perf_counter_ns()-start)
    return int(median(durations))


def evaluate_model(alias, layer):
    probe = Probe(alias)
    probe.model.requires_grad_(False)
    train = quartets("train", probe.tokenizer)
    test = quartets("test", probe.tokenizer)
    _, states = probe.run(*train, capture=(layer,))
    basis, _ = role_basis(states[layer])
    edits = {}
    scores = {}
    tangent_explanation = []
    path_explanation = []
    actual_donor = []
    path_directions = []
    exact_clean, outputs = [], []
    maximum_clean_gap = 0.
    for start in range(0, len(test[1]), BATCH):
        indices = slice(start, start+BATCH)
        encoding, keys = slice_encoding(test[0], indices), test[1][indices]
        tape, clean = capture_suffix(probe, encoding, keys, layer)
        reopened = tape.score()
        clean_error = float((reopened-clean).abs().max())
        maximum_clean_gap = max(maximum_clean_gap, clean_error)
        assert clean_error < 1e-7
        exact_clean.append(clean)
        variants = donor_arms(tape.last_states, basis, torch.Generator().manual_seed(48112+layer))
        donor = variants["full_donor"]
        budget = variants["role_subspace"].norm(dim=1, keepdim=True)
        gradients = [tape.gradient(t*donor) for t in GRID]
        first = gradients[0]
        integrated = (.5*gradients[0] + sum(gradients[1:-1]) + .5*gradients[-1])/(len(GRID)-1)
        path_direction = unit(integrated)
        path_directions.append(path_direction)
        labels = LABEL.repeat(len(keys)//4)[:, None]
        output_direction = unit(tape.readout.to(torch.float64))
        candidate = {"full_donor": donor, "role_subspace": variants["role_subspace"],
                     "same_radius_random": variants["equal_norm_random"],
                     "local_donor_projection": capped_projection(donor, unit(first), budget),
                     "path_donor_projection": capped_projection(donor, path_direction, budget),
                     "output_weights_donor_projection": capped_projection(donor, output_direction, budget),
                     "targeted_output_weights": -labels * output_direction * budget,
                     "targeted_readout_gradient": -labels * unit(first) * budget}
        for name, edit in candidate.items():
            assert name == "full_donor" or torch.all(edit.norm(dim=1) <= budget.squeeze(1) + 1e-10)
            edits.setdefault(name, []).append(edit)
            scores.setdefault(name, []).append(tape.score(edit))
        effect = scores["full_donor"][-1]-clean
        actual_donor.append(effect)
        tangent_explanation.append((first*donor).sum(dim=1))
        path_explanation.append((integrated*donor).sum(dim=1))
        outputs.append({"start": start, "baseline": clean.tolist(),
                        **{name: scores[name][-1].tolist() for name in scores}})
        if start == 0:
            # Both paths consume the same fixed 12 pretokenized prompts and score the same logits.
            timing = {"full_model_median_ns": measured_ns(lambda: probe.run(encoding, keys), 3),
                      "cached_suffix_median_ns": measured_ns(tape.score, 7),
                      "batch_size": len(keys), "sequence_width": encoding["input_ids"].shape[1]}
    baseline = torch.cat(exact_clean)
    saved_scores = {name: torch.cat(values) for name, values in scores.items()}
    # Independently evaluate the finite, input-conditioned path projection through full live hooks.
    live, _ = probe.run(*test, edit_layer=layer, edits=torch.cat(edits["path_donor_projection"]))
    live_error = float((live-saved_scores["path_donor_projection"]).abs().max())
    assert live_error < 1e-7
    restored, _ = probe.run(*test)
    assert torch.equal(restored, baseline)
    measured = torch.cat(actual_donor)
    energies = torch.linalg.svdvals(torch.cat(path_directions)).square()
    energy_cdf = energies.cumsum(dim=0)/energies.sum()
    return {"revision": probe.revision, "block": layer, "held_out_rows": len(baseline),
            "maximum_clean_gap": maximum_clean_gap, "maximum_live_edit_gap": live_error,
            "clean_replay_restored_bitwise": True,
            "effects": {name: {**causal_scores(baseline, score),
                               "mean_edit_norm": float(torch.cat(edits[name]).norm(dim=1).mean())}
                        for name, score in saved_scores.items()},
            "donor_delta_prediction": {"tangent": summarize_error(torch.cat(tangent_explanation), measured),
                                       "path_integral": summarize_error(torch.cat(path_explanation), measured)},
            "direction_variability": {"top_four_energy_fraction": float(energy_cdf[3]),
                                      "rank_at_90_percent_energy": int(torch.searchsorted(energy_cdf, .9)) + 1},
            "timing_ns": timing, "fixed_batch_scores": outputs}


def reproducible(report):
    return {**report, "models": {name: {key: value for key, value in row.items() if key != "timing_ns"}
                                 for name, row in report["models"].items()}}


def main():
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--reload", action="store_true")
    parser.add_argument("--threads", type=int, default=8)
    opts = parser.parse_args()
    torch.set_num_threads(opts.threads)
    previous = json.loads(PREVIOUS.read_text(encoding="utf-8"))["models"]
    report = {"format": "visuaml-local-binding-gradients-v1", "grid": list(GRID),
              "threads": torch.get_num_threads(), "torch": str(torch.__version__), "models": {}}
    for model in MODELS:
        row = evaluate_model(model, previous[model]["selected_zero_based_block"])
        report["models"][model] = row
        print(model, row["effects"], row["donor_delta_prediction"], row["timing_ns"], flush=True)
    if opts.write:
        OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    if opts.reload:
        assert reproducible(json.loads(OUT.read_text(encoding="utf-8"))) == reproducible(report)
        print("Reproduced both model interventions and gradient replays.")


if __name__ == "__main__":
    main()
