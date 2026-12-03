"""Compare response-weighted and reconstruction writes within a shared rank and norm budget."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
import transformers

import _visuaml_source  # noqa: F401
from bench_qwen2b_rank_writes import cache_matrix
from bench_qwen2b_shared_write_basis import DISTRACTOR, TEST_CASES
from bench_qwen_recall_evaluation import timed
from bench_qwen_recall_fresh import matched_queries
from qwen_attention_code_edit import ARCHIVE, COUNTRY, NOTEBOOK, generate_batch, prepare
from trace_qwen_memory_edit import Experiment
from visuaml.fast_weights import response_weighted_step


PROBE_STEP = 0.125
GUARD_WEIGHT = 4.0
RIDGE = 0.05
HIDDEN_TARGET = "\nThe code written in the notebook is"
HIDDEN_GUARD = "\nThe code stored in the archive is"
ARMS = ("old", "corrected_text", "full_window", "reconstruction", "target_only", "protected",
        "protected_norm_reconstruction")


def patch(exp, base, original, layers, window, writes):
    cache = exp.repeat_cache(base, len(writes))
    for index, write in enumerate(writes):
        updated = original + write.reshape_as(original)
        for j, layer in enumerate(layers):
            for k, field in enumerate(("keys", "values")):
                dest = getattr(cache.layers[layer], field)[index, :, window, :]
                dest.copy_(updated[:, 2 * j + k].transpose(0, 1).to(dest))
    return cache


def measure_pair(exp, cache, cue, expected, rival, batch_size):
    logits = exp.replay(cue, exp.repeat_cache(cache, 1), batch_size).logits[:, -1].float()
    return (logits[:, expected] - logits[:, rival]).cpu().double().numpy()


def measure_case(exp, layers, probes, entity, previous, updated):
    row = {"entity": entity, "old": previous, "new": updated}
    case = prepare(exp, entity, previous, updated, DISTRACTOR)
    if case is None:
        return dict(row, excluded="prefix alignment")
    texts, prefixes, (old, new), country, _, spans = case
    if old[0] == new[0] or any(exp.ids(text + cue) != prefix + exp.ids(cue)
                               for text, prefix in zip(texts, prefixes, strict=True)
                               for cue in probes.values()):
        return dict(row, excluded="cue alignment or shared first code token")
    queries = {name: exp.ids(text) for name, text in probes.items()}
    (base, donor), prefill_seconds = timed(exp.device, lambda: tuple(exp.prefill(ids) for ids in prefixes))
    window = slice(spans["code"].start, spans["distractor"].start)

    def geometry():
        original = cache_matrix(base, layers, window).cpu().double()
        delta = (cache_matrix(donor, layers, window).cpu().double() - original).flatten(1)
        left, singular, right = torch.linalg.svd(delta, full_matrices=False)
        return original, delta, left[:, :2], singular[:2], right[:2]

    (original, delta, left, singular, right), geometry_seconds = timed(exp.device, geometry)
    radius = float(singular.norm())
    if radius == 0.:
        return dict(row, excluded="zero donor difference")
    reconstruction_coords = torch.diag(singular).flatten().numpy() / radius

    def write(coords):
        return radius * (left @ torch.as_tensor(coords, dtype=left.dtype).reshape(2, 2) @ right)

    def sense():
        # The four outer products are Frobenius-orthonormal. All write
        # coefficients use the same unit ball, scaled by the SVD edit norm.
        offsets = PROBE_STEP * np.eye(4)
        coordinates = np.concatenate((np.zeros((1, 4)), offsets, -offsets))
        cache = patch(exp, base, original, layers, window, [write(x) for x in coordinates])
        return np.stack([
            measure_pair(exp, cache, queries["fit_target"], new[0], old[0], len(coordinates)),
            measure_pair(exp, cache, queries["fit_guard"], old[0], new[0], len(coordinates)),
        ])

    measurements, sense_seconds = timed(exp.device, sense)
    origin = measurements[:, 0]
    jacobian = (measurements[:, 1:5] - measurements[:, 5:]) / (2 * PROBE_STEP)
    demand = [max(0., 1. - origin[0])]
    arms = {"old": torch.zeros_like(delta), "full_window": delta,
            "reconstruction": write(reconstruction_coords)}
    coordinates = {"reconstruction": reconstruction_coords}
    fit_receipts, fit_times = {}, {}
    for name, weight in (("target_only", 0.), ("protected", GUARD_WEIGHT)):
        (coords, fit_receipts[name]), fit_times[name] = timed(exp.device, lambda: response_weighted_step(
            jacobian[:1], demand, jacobian[1:], radius=1., guard_weight=weight, ridge=RIDGE
        ))
        coordinates[name] = coords
        arms[name] = write(coords)
    matched = reconstruction_coords * np.linalg.norm(coordinates["protected"])
    coordinates["protected_norm_reconstruction"] = matched
    arms["protected_norm_reconstruction"] = write(matched)

    outcomes, verify = {}, {}
    expected = {"completion": new, "question": new, "country": country,
                "hidden_target": new, "hidden_guard": old, "fit_target": new, "fit_guard": old}
    for name in ARMS:
        def verify_arm():
            cache = (patch(exp, base, original, layers, window, [arms[name]])
                     if name != "corrected_text" else donor)
            reads = {probe: generate_batch(exp, queries[probe], exp.repeat_cache(cache, 1), gold, 1)[0]
                     for probe, gold in expected.items()}
            pairs = [measure_pair(exp, cache, queries[probe], gold, rival, 1)[0]
                     for probe, gold, rival in (("fit_target", new[0], old[0]), ("fit_guard", old[0], new[0]))]
            return {"reads": reads, "fit_pair_margins": pairs}

        outcomes[name], verify[name] = timed(exp.device, verify_arm)
    row.update(outcomes=outcomes, norm=radius, write_norms={name: float(item.norm()) for name, item in arms.items()},
               fit_measurements=measurements.tolist(), jacobian=jacobian.tolist(), fit_receipts=fit_receipts,
               coordinates={name: item.tolist() for name, item in coordinates.items()},
               predicted_fit_margins={name: (origin + jacobian @ item).tolist()
                                      for name, item in coordinates.items()},
               seconds={"prefill": prefill_seconds, "geometry": geometry_seconds, "sense": sense_seconds,
                        "fit": fit_times, "verify": verify})
    return row


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    exp = Experiment(args.checkpoint, args.device)
    layers = [i for i, kind in enumerate(exp.model.config.text_config.layer_types) if kind == "full_attention"]
    probes = dict(matched_queries(exp), country=COUNTRY, fit_target=NOTEBOOK, fit_guard=ARCHIVE,
                  hidden_target=HIDDEN_TARGET, hidden_guard=HIDDEN_GUARD)
    rows = []
    for case in TEST_CASES:
        rows.append(measure_case(exp, layers, probes, *case))
        print(case[0], flush=True)
    return {"checkpoint": args.checkpoint.name, "device": str(exp.device), "torch": torch.__version__,
            "transformers": transformers.__version__, "layers": layers, "rank": 2,
            "config_sha256": sha256((args.checkpoint / "config.json").read_bytes()).hexdigest(),
            "tokenizer_sha256": sha256((args.checkpoint / "tokenizer.json").read_bytes()).hexdigest(),
            "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "probes": probes, "probe_step": PROBE_STEP, "guard_weight": GUARD_WEIGHT,
            "ridge": RIDGE, "distractor": DISTRACTOR, "results": rows}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf8")
